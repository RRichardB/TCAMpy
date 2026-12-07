import sys
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import MaxNLocator
from scipy import stats


class TumorDatasetAnalysis:
    """
    Class for analysing a dataset of tumor simulations, where the mutation
    rate was randomized and every other parameter stayed the same.

    Parameters:
        path (str): path of the excel file with the simulations
        n_groups (int): number of equal-width mutation rate groups (default 4)
        outlier_k (float): Tukey fence multiplier for outlier detection (default 1.5)
        alpha (float): significance level of the statistical tests (default 0.05)
    """

    def __init__(self, path, n_groups=4, outlier_k=1.5, alpha=0.05):
        self.path        = path
        self.n_groups    = n_groups
        self.outlier_k   = outlier_k
        self.alpha       = alpha

        # Column names in the excel file
        self.col_m       = "M"
        self.col_size    = "Tumor size"
        self.col_ratio   = "+/- mutations"
        self.col_group   = "M group"

        # Colors: inliers, outliers, text, fit line (same meaning in every plot)
        self.c_main      = "#2a78d6"
        self.c_outlier   = "#eb6834"
        self.c_text      = "#0b0b0b"
        self.c_muted     = "#52514e"
        self.c_grid      = "#e3e2de"

        self.data        = None
        self.load_data()

    # ---------------------------------------------------------------------
    def load_data(self):
        """
        Reads the excel file and stores all the simulation data in self.data.
        Missing or non-numeric values (and infinite values, e.g. from a
        division by zero) become np.nan in the three analysed columns.
        """

        df = pd.read_excel(self.path)

        missing = [c for c in (self.col_m, self.col_size, self.col_ratio)
                   if c not in df.columns]
        if missing:
            raise KeyError(f"Missing column(s) in {self.path}: {missing}")

        for col in (self.col_m, self.col_size, self.col_ratio):
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)

        self.data = df
        self.assign_groups()

    # ---------------------------------------------------------------------
    def assign_groups(self):
        """
        Divides the simulations into groups of equal-width mutation rate ranges
        (with the default 1-20 range and 4 groups: 1-5, 6-10, 11-15, 16-20).
        The group is saved in the 'M group' column (NaN if the rate is missing).
        """

        m     = self.data[self.col_m]
        edges = np.linspace(m.min(), m.max(), self.n_groups + 1)
        bins  = pd.cut(m, edges, include_lowest=True)

        # Name the groups by the lowest and highest rate they contain
        names = {}
        for interval in bins.cat.categories:
            vals = m[bins == interval]
            if len(vals) > 0:
                names[interval] = f"{vals.min():g}-{vals.max():g}"

        grouped = bins.map(names)
        order   = list(names.values())
        self.data[self.col_group] = pd.Categorical(grouped, categories=order, ordered=True)

    # ---------------------------------------------------------------------
    def find_outliers(self, values):
        """
        Finds the outliers of a right-skewed, positive variable. The Tukey
        rule (Q1 - k*IQR, Q3 + k*IQR) is applied on the log10 scale, because
        a ratio is symmetric there. Zeros are real values (no positive
        mutations) and NaNs are missing, so neither is flagged as outlier.

        Parameters:
            values (pd.Series): the values to check

        Returns:
            tuple: boolean mask (True = outlier), lower and upper fence (original scale)
        """

        values   = pd.Series(values, dtype=float)
        positive = values > 0
        logs     = np.log10(values[positive])

        q1, q3   = logs.quantile([0.25, 0.75])
        iqr      = q3 - q1
        low      = q1 - self.outlier_k * iqr
        high     = q3 + self.outlier_k * iqr

        mask = pd.Series(False, index=values.index)
        mask[positive] = (logs < low) | (logs > high)
        return mask, 10 ** low, 10 ** high

    # ---------------------------------------------------------------------
    def fit_trendline(self, x, y):
        """
        Fits a straight line, and calculates the Spearman correlation.

        Parameters:
            x, y (array-like): the values to compare (NaN pairs are dropped)

        Returns:
            dict: slope, intercept, Spearman rho and p value, number of points
        """

        pairs = pd.DataFrame({"x": x, "y": y}).dropna()
        fit   = stats.linregress(pairs["x"], pairs["y"])
        rho, p = stats.spearmanr(pairs["x"], pairs["y"])
        return {"slope": fit.slope, "intercept": fit.intercept,
                "rho": rho, "p": p, "n": len(pairs)}

    # ---------------------------------------------------------------------
    @staticmethod
    def format_p(p):
        """Formats a p value for printing and legends."""

        return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

    # ---------------------------------------------------------------------
    def style_axes(self, ax, title, xlabel, ylabel):
        """
        Applies the common look to an axis: title, labels, recessive grid.

        Parameters:
            ax (Axes): the axis to style
            title, xlabel, ylabel (str): texts of the plot
        """

        ax.set_title(title, fontsize=12, color=self.c_text, loc="left", fontweight="bold")
        ax.set_xlabel(xlabel, color=self.c_muted)
        ax.set_ylabel(ylabel, color=self.c_muted)
        ax.tick_params(colors=self.c_muted)
        if xlabel.startswith("Mutation rate (M)"):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, color=self.c_grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(self.c_grid)

    # ---------------------------------------------------------------------
    def plot_ratio_distribution(self, ax):
        """
        Plots the distribution of the positive/negative mutation ratio
        as a histogram on a log axis. Outliers have a different color.
        Ratios of zero cannot be shown on a log axis, they are counted in the legend.

        Parameters:
            ax (Axes): the axis to draw on
        """

        ratio            = self.data[self.col_ratio]
        outlier, _, _    = self.find_outliers(ratio)
        positive         = ratio > 0

        inliers  = ratio[positive & ~outlier]
        outliers = ratio[positive & outlier]
        bins     = np.logspace(np.log10(ratio[positive].min()),
                               np.log10(ratio[positive].max()), 40)

        ax.hist([inliers, outliers], bins=bins, stacked=True,
                color=[self.c_main, self.c_outlier],
                label=[f"Within limits (n = {len(inliers)})",
                       f"Outliers (n = {len(outliers)})"])
        ax.axvline(1, color=self.c_muted, linestyle=":", linewidth=1.5)
        ax.text(0.9, 0.97, "equal numbers → ", transform=ax.get_xaxis_transform(),
                color=self.c_muted, fontsize=9, va="top", ha="right")
        ax.plot([], [], " ", label=f"Zero ratio, not shown (n = {int((ratio == 0).sum())})")
        ax.plot([], [], " ", label=f"Missing (n = {int(ratio.isna().sum())})")

        ax.set_xscale("log")
        ax.legend(frameon=False, labelcolor=self.c_muted)
        self.style_axes(ax, "Distribution of the positive/negative mutation ratio",
                        "Positive / negative mutations (log scale)", "Simulations")

    # ---------------------------------------------------------------------
    def plot_size_vs_mutation(self, ax):
        """
        Dot plot with a linear trendline: mutation rate and final tumor size.
        The rate takes whole numbers only, so the dots get a small horizontal jitter.

        Parameters:
            ax (Axes): the axis to draw on
        """

        m, size = self.data[self.col_m], self.data[self.col_size]
        fit     = self.fit_trendline(m, size)
        jitter  = np.random.default_rng(0).uniform(-0.25, 0.25, len(m))

        ax.scatter(m + jitter, size, s=14, color=self.c_main, alpha=0.4, linewidths=0)

        x = np.array([m.min(), m.max()])
        ax.plot(x, fit["intercept"] + fit["slope"] * x, color=self.c_text, linewidth=2,
                label=(f"Linear fit: {fit['slope']:+.1f} cells per +1 M\n"
                       f"Spearman ρ = {fit['rho']:.2f}, {self.format_p(fit['p'])}"))

        ax.legend(frameon=False, labelcolor=self.c_muted)
        self.style_axes(ax, "Mutation rate and final tumor size",
                        "Mutation rate (M)", "Tumor size (cells)")

    # ---------------------------------------------------------------------
    def plot_ratio_vs_mutation(self, ax):
        """
        Dot plot with a trendline: mutation rate and positive/negative mutation ratio.
        The ratio is on a log axis and the trendline is fitted on log10(ratio),
        so it is a straight line that shows the multiplicative change per unit of M.
        Ratios of zero cannot be shown on a log axis, and they are left out of the fit.

        Parameters:
            ax (Axes): the axis to draw on
        """

        m, ratio      = self.data[self.col_m], self.data[self.col_ratio]
        outlier, _, _ = self.find_outliers(ratio)
        positive      = ratio > 0
        jitter        = np.random.default_rng(1).uniform(-0.25, 0.25, len(m))

        fit = self.fit_trendline(m[positive], np.log10(ratio[positive]))

        keep = positive & ~outlier
        ax.scatter((m + jitter)[keep], ratio[keep], s=14, color=self.c_main,
                   alpha=0.4, linewidths=0, label="Ratio")
        keep = positive & outlier
        ax.scatter((m + jitter)[keep], ratio[keep], s=14, color=self.c_outlier,
                   alpha=0.7, linewidths=0, label="Outliers")

        x = np.array([m.min(), m.max()])
        ax.plot(x, 10 ** (fit["intercept"] + fit["slope"] * x), color=self.c_text, linewidth=2,
                label=(f"Log-linear fit: ×{10 ** fit['slope']:.3f} per +1 M\n"
                       f"Spearman ρ = {fit['rho']:.2f}, {self.format_p(fit['p'])}"))

        ax.set_yscale("log")
        ax.legend(frameon=False, labelcolor=self.c_muted)
        self.style_axes(ax, "Mutation rate and positive/negative mutation ratio",
                        "Mutation rate (M)",
                        f"Positive / negative mutations (log scale, "
                        f"{int((ratio == 0).sum())} zeros not shown)")

    # ---------------------------------------------------------------------
    def plot_group_comparison(self, ax):
        """
        Boxplot of the final tumor size in the mutation rate groups.
        The diamond is the group mean.

        Parameters:
            ax (Axes): the axis to draw on
        """

        groups = [g[self.col_size].dropna().values
                  for _, g in self.data.groupby(self.col_group, observed=True)]
        names  = [f"{name}\n(n = {len(vals)})"
                  for name, vals in zip(self.data[self.col_group].cat.categories, groups)]

        ax.boxplot(groups, tick_labels=names, showmeans=True, widths=0.55,
                   patch_artist=True,
                   boxprops=dict(facecolor=self.c_main, alpha=0.35, edgecolor=self.c_main),
                   medianprops=dict(color=self.c_text, linewidth=2),
                   whiskerprops=dict(color=self.c_muted),
                   capprops=dict(color=self.c_muted),
                   flierprops=dict(marker="o", markersize=3, markerfacecolor=self.c_muted,
                                   markeredgecolor="none", alpha=0.5),
                   meanprops=dict(marker="D", markerfacecolor=self.c_text,
                                  markeredgecolor="white", markersize=7))

        self.style_axes(ax, "Final tumor size by mutation rate group",
                        "Mutation rate group (M)", "Tumor size (cells)")

    # ---------------------------------------------------------------------
    def ratio_statistics(self):
        """
        Prints the average positive/negative mutation ratio with its standard
        deviation, ignoring the outliers (and the missing values).

        Returns:
            dict: mean, standard deviation and counts
        """

        ratio                = self.data[self.col_ratio]
        outlier, low, high   = self.find_outliers(ratio)
        valid                = ratio[ratio.notna() & ~outlier]

        result = {"mean": valid.mean(), "sd": valid.std(), "median": valid.median(),
                  "n_used": len(valid), "n_outliers": int(outlier.sum()),
                  "n_missing": int(ratio.isna().sum()), "n_total": len(ratio)}

        print("\n=== Positive/negative mutation ratio ===")
        print(f"Simulations: {result['n_total']}  |  missing (NaN): {result['n_missing']}  "
              f"|  outliers: {result['n_outliers']}  |  used: {result['n_used']}")
        print(f"Outlier limits (Tukey on log10 scale, k = {self.outlier_k}): "
              f"{low:.3f} - {high:.3f}")
        print(f"Mean ± SD (outliers ignored): {result['mean']:.3f} ± {result['sd']:.3f}")
        print(f"Median (outliers ignored): {result['median']:.3f}")
        return result

    # ---------------------------------------------------------------------
    def compare_groups(self):
        """
        Tests whether the final tumor size differs between the mutation rate groups.
        Checks the assumptions (Shapiro-Wilk per group, Levene across groups), and runs
        the Kruskal-Wallis test (no normality needed) and a one-way ANOVA for reference.
        If the Kruskal-Wallis test is significant, all pairs of groups are compared
        with Mann-Whitney U tests, Bonferroni-corrected.

        Returns:
            dict: the results of the tests
        """

        sizes = {name: g[self.col_size].dropna().values
                 for name, g in self.data.groupby(self.col_group, observed=True)}
        arrays = list(sizes.values())
        n, k   = sum(len(a) for a in arrays), len(arrays)

        print(f"\n=== Final tumor size in {k} mutation rate groups ===")
        for name, a in sizes.items():
            print(f"M {name:>6}: n = {len(a):4d}  mean = {a.mean():8.1f}  "
                  f"SD = {a.std(ddof=1):7.1f}  median = {np.median(a):8.1f}  "
                  f"Shapiro-Wilk {self.format_p(stats.shapiro(a)[1])}")

        levene    = stats.levene(*arrays)
        kruskal   = stats.kruskal(*arrays)
        anova     = stats.f_oneway(*arrays)
        eta_sq    = (kruskal.statistic - k + 1) / (n - k)
        result    = {"levene_p": levene.pvalue, "kruskal_H": kruskal.statistic,
                     "kruskal_p": kruskal.pvalue, "eta_sq_H": eta_sq,
                     "anova_F": anova.statistic, "anova_p": anova.pvalue, "pairs": {}}

        print(f"\nLevene (equal variances): {self.format_p(levene.pvalue)}")
        print(f"Kruskal-Wallis: H({k - 1}) = {kruskal.statistic:.2f}, "
              f"{self.format_p(kruskal.pvalue)}, effect size eta²_H = {eta_sq:.4f}")
        print(f"One-way ANOVA:  F({k - 1}, {n - k}) = {anova.statistic:.2f}, "
              f"{self.format_p(anova.pvalue)}")

        if kruskal.pvalue < self.alpha:
            pairs = list(itertools.combinations(sizes, 2))
            print(f"\nSignificant difference (alpha = {self.alpha}). "
                  f"Pairwise Mann-Whitney U, Bonferroni-corrected ({len(pairs)} pairs):")
            for a, b in pairs:
                p = stats.mannwhitneyu(sizes[a], sizes[b]).pvalue
                p_corr = min(p * len(pairs), 1.0)
                result["pairs"][(a, b)] = p_corr
                print(f"  M {a} vs M {b}: {self.format_p(p_corr)}"
                      f"{'  *' if p_corr < self.alpha else ''}")
        else:
            print(f"\nNo significant difference in final tumor size between the groups "
                  f"(alpha = {self.alpha}).")
        return result

    # ---------------------------------------------------------------------
    def make_figure(self, save_path=None):
        """
        Creates the single figure with all the plots as subplots.

        Parameters:
            save_path (str, optional): file to save the figure to

        Returns:
            matplotlib.figure.Figure: the figure
        """

        fig, axs = plt.subplots(2, 2, figsize=(14, 10.5))
        fig.patch.set_facecolor("#fcfcfb")

        self.plot_ratio_distribution(axs[0, 0])
        self.plot_group_comparison(axs[0, 1])
        self.plot_size_vs_mutation(axs[1, 0])
        self.plot_ratio_vs_mutation(axs[1, 1])

        for ax in axs.flat:
            ax.set_facecolor("#fcfcfb")

        fig.suptitle(f"Tumor simulations with randomized mutation rate "
                     f"(n = {len(self.data)})", fontsize=15, color=self.c_text)
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
        return fig

    # ---------------------------------------------------------------------
    def run(self, save_path="tumor_analysis.png"):
        """
        Runs the whole analysis: prints the statistics and shows the figure.

        Parameters:
            save_path (str, optional): file to save the figure to
        """

        self.ratio_statistics()
        self.compare_groups()
        self.make_figure(save_path)
        plt.show()


if __name__ == "__main__":
    file = sys.argv[1] if len(sys.argv) > 1 else "mutation_dataset_control.xlsx"
    TumorDatasetAnalysis(file).run()