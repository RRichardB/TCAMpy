import sys
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats


class ImmuneStrengthAnalysis:
    """
    Class for analysing a dataset of tumor simulations, where the immune
    strength (I) was randomized between 0 and 5 and every other parameter
    stayed the same. The influence of I on the final cell count is tested.

    Tumors that died out are part of the analysis: they have empty result
    cells and 'Extinct' in the 'Status' column, and they count as 0 cells.

    Parameters:
        path (str): path of the excel file with the simulations
        alpha (float): significance level of the statistical tests (default 0.05)
    """

    def __init__(self, path, alpha=0.05):
        self.path        = path
        self.alpha       = alpha

        # Column names in the excel file (the lookup ignores upper/lower case)
        self.col_i       = "I"
        self.col_size    = "Tumor size"
        self.col_status  = "Status"
        self.col_group   = "I group"
        self.col_extinct = "Extinct"

        # Colors: surviving tumors, extinct tumors, text (same meaning in every plot)
        self.c_main      = "#2a78d6"
        self.c_extinct   = "#eb6834"
        self.c_text      = "#0b0b0b"
        self.c_muted     = "#52514e"
        self.c_grid      = "#e3e2de"

        self.data        = None
        self.results     = {}
        self.load_data()

    # ---------------------------------------------------------------------
    def load_data(self):
        """
        Reads the excel file and stores all the simulation data in self.data.
        A simulation is extinct if the Status is 'Extinct' (or the size is 0),
        and then its empty tumor size becomes 0 cells. Any other missing or
        non-numeric size stays np.nan (unknown, not tested). Rows without an
        immune strength are dropped, as they cannot be assigned to a group.
        """

        df = pd.read_excel(self.path)

        # Find the columns, whatever their capitalization is
        lookup = {str(c).strip().lower(): c for c in df.columns}
        for name in (self.col_i, self.col_size):
            if name.lower() not in lookup:
                raise KeyError(f"Missing column '{name}' in {self.path}")
        df = df.rename(columns={lookup[n.lower()]: n
                                for n in (self.col_i, self.col_size, self.col_status)
                                if n.lower() in lookup})
        if self.col_status not in df.columns:
            df[self.col_status] = np.nan
        # Text column (an empty column is read as float, which cannot hold text)
        df[self.col_status] = df[self.col_status].astype(object)

        df[self.col_i]    = pd.to_numeric(df[self.col_i], errors="coerce")
        df[self.col_size] = pd.to_numeric(df[self.col_size], errors="coerce")
        df[self.col_size] = df[self.col_size].replace([np.inf, -np.inf], np.nan)

        # Extinct tumors: empty size -> 0 cells
        flagged = df[self.col_status].astype(str).str.strip().str.lower() == "extinct"
        extinct = flagged | (df[self.col_size] == 0)
        conflict = int((flagged & (df[self.col_size] > 0)).sum())
        if conflict:
            print(f"Warning: {conflict} row(s) are marked 'Extinct' but have a "
                  f"tumor size above 0; they are counted as extinct.")
        df.loc[extinct, self.col_size]   = 0
        df.loc[extinct, self.col_status] = "Extinct"
        df[self.col_extinct] = extinct

        self.n_no_i       = int(df[self.col_i].isna().sum())
        self.n_no_size    = int((df[self.col_size].isna() & df[self.col_i].notna()).sum())
        self.data         = df[df[self.col_i].notna()].copy()

        self.assign_groups()

    # ---------------------------------------------------------------------
    def assign_groups(self):
        """
        Divides the simulations into groups by immune strength (one group for
        every whole I value). The group is saved in the 'I group' column.
        """

        i      = self.data[self.col_i].round().astype(int)
        levels = [int(v) for v in sorted(i.unique())]
        if len(levels) < 2:
            raise ValueError(f"At least two different I values are needed, "
                             f"found: {levels}")

        self.levels = levels
        self.data[self.col_group] = pd.Categorical(
            i.map(lambda v: f"I = {v}"),
            categories=[f"I = {v}" for v in levels], ordered=True)

    # ---------------------------------------------------------------------
    def get_samples(self):
        """
        Collects the final cell counts of every group (extinct tumors = 0,
        unknown sizes left out).

        Returns:
            dict: group name -> numpy array of tumor sizes
        """

        return {name: g[self.col_size].dropna().values
                for name, g in self.data.groupby(self.col_group, observed=True)}

    # ---------------------------------------------------------------------
    @staticmethod
    def format_p(p):
        """Formats a p value for printing and legends."""

        if np.isnan(p):
            return "p = n/a"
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
        ax.grid(True, axis="y", color=self.c_grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(self.c_grid)

    # ---------------------------------------------------------------------
    def describe_groups(self):
        """
        Prints the number of simulations, the number and percentage of extinct
        tumors, and the final cell count (extinct = 0) of every I group.

        Returns:
            pd.DataFrame: the summary table
        """

        rows = []
        for name, g in self.data.groupby(self.col_group, observed=True):
            size = g[self.col_size].dropna()
            rows.append({
                "group":      name,
                "n":          len(g),
                "extinct":    int(g[self.col_extinct].sum()),
                "extinct %":  100 * g[self.col_extinct].mean(),
                "surv/ext":   ((len(g) - g[self.col_extinct].sum()) / g[self.col_extinct].sum()
                               if g[self.col_extinct].sum() > 0 else np.inf),
                "mean":       size.mean(),
                "SD":         size.std(ddof=1),
                "median":     size.median(),
                "Q1":         size.quantile(0.25),
                "Q3":         size.quantile(0.75),
            })
        table = pd.DataFrame(rows).set_index("group")

        print("\n=== Final cell count by immune strength (extinct tumors = 0 cells) ===")
        print(f"Simulations: {len(self.data)}  |  without I value (dropped): {self.n_no_i}  "
              f"|  unknown size (not tested): {self.n_no_size}  "
              f"|  extinct: {int(self.data[self.col_extinct].sum())}")
        print(table.to_string(float_format=lambda v: f"{v:,.1f}"))

        self.results["summary"] = table
        return table

    # ---------------------------------------------------------------------
    def check_normality(self):
        """
        Checks the normality of the final cell count in every group with the
        Shapiro-Wilk test (extinct tumors included). A group where all values
        are the same (e.g. all tumors extinct) cannot be tested, and counts
        as not normal.

        Returns:
            dict: group name -> Shapiro-Wilk p value (np.nan if not testable)
        """

        print("\n=== Normality of the final cell count (Shapiro-Wilk, per group) ===")
        p_values = {}
        for name, a in self.get_samples().items():
            if len(a) < 3 or np.ptp(a) == 0:
                p_values[name] = np.nan
                print(f"{name}: n = {len(a):4d}  not testable (fewer than 3 values "
                      f"or all values equal)")
            else:
                p_values[name] = stats.shapiro(a).pvalue
                verdict = "normal" if p_values[name] >= self.alpha else "NOT normal"
                print(f"{name}: n = {len(a):4d}  W = {stats.shapiro(a).statistic:.3f}  "
                      f"{self.format_p(p_values[name])}  -> {verdict}")

        self.results["normal"] = all(p >= self.alpha for p in p_values.values()
                                     if not np.isnan(p)) and not any(
                                         np.isnan(p) for p in p_values.values())
        print("All groups normal." if self.results["normal"] else
              "At least one group is not normal (or could not be tested).")

        self.results["shapiro"] = p_values
        return p_values

    # ---------------------------------------------------------------------
    def test_extinction(self):
        """
        Tests whether the chance of extinction depends on the immune strength
        (chi-square test of independence on the groups x extinct/survived table).

        Returns:
            dict: chi-square statistic, p value, degrees of freedom (or None)
        """

        print("\n=== Chance of extinction by immune strength ===")
        extinct = self.data.groupby(self.col_group, observed=True)[self.col_extinct]
        table   = pd.DataFrame({"extinct": extinct.sum(),
                                "survived": extinct.count() - extinct.sum()})

        if table["extinct"].sum() == 0 or table["survived"].sum() == 0:
            print("Tumors either all survived or all died out, nothing to test.")
            self.results["extinction"] = None
            return None

        chi2, p, dof, expected = stats.chi2_contingency(table.values)
        print(f"Chi-square test: chi2({dof}) = {chi2:.2f}, {self.format_p(p)}")
        if (expected < 5).any():
            print("Note: some expected counts are below 5, the test is approximate.")

        self.results["extinction"] = {"chi2": chi2, "p": p, "dof": dof}
        return self.results["extinction"]

    # ---------------------------------------------------------------------
    def compare_groups(self):
        """
        Tests whether the final cell count differs between the I groups.
        The test follows from the assumptions: a one-way ANOVA if every group
        is normal and the variances are equal (Levene), otherwise the
        Kruskal-Wallis test (no normality needed). If the result is significant,
        all pairs of groups are compared (Tukey HSD after ANOVA, Mann-Whitney U
        with Bonferroni correction after Kruskal-Wallis). The Spearman
        correlation between I and the cell count shows the direction of the trend.

        Returns:
            dict: the results of the tests
        """

        if "normal" not in self.results:
            self.check_normality()

        samples = self.get_samples()
        names   = list(samples)
        arrays  = list(samples.values())
        n, k    = sum(len(a) for a in arrays), len(arrays)

        levene = stats.levene(*arrays)
        equal_var = levene.pvalue >= self.alpha
        use_anova = bool(self.results["normal"] and equal_var)

        print(f"\n=== Does the immune strength change the final cell count? ({k} groups) ===")
        print(f"Levene (equal variances): {self.format_p(levene.pvalue)}")
        reason = ("all groups are normal and the variances are equal" if use_anova
                  else "the groups are not all normal" if not self.results["normal"]
                  else "the variances are not equal")
        print(f"Chosen test: {'one-way ANOVA' if use_anova else 'Kruskal-Wallis'} "
              f"({reason})")

        result = {"levene_p": levene.pvalue, "test": "ANOVA" if use_anova else "Kruskal-Wallis",
                  "pairs": {}}

        if use_anova:
            anova = stats.f_oneway(*arrays)
            eta_sq = (anova.statistic * (k - 1)) / (anova.statistic * (k - 1) + n - k)
            result.update({"stat": anova.statistic, "p": anova.pvalue, "effect": eta_sq})
            print(f"One-way ANOVA: F({k - 1}, {n - k}) = {anova.statistic:.2f}, "
                  f"{self.format_p(anova.pvalue)}, effect size eta² = {eta_sq:.4f}")
        else:
            kruskal = stats.kruskal(*arrays)
            eta_sq  = (kruskal.statistic - k + 1) / (n - k)
            result.update({"stat": kruskal.statistic, "p": kruskal.pvalue, "effect": eta_sq})
            print(f"Kruskal-Wallis: H({k - 1}) = {kruskal.statistic:.2f}, "
                  f"{self.format_p(kruskal.pvalue)}, effect size eta²_H = {eta_sq:.4f}")

        data  = self.data.dropna(subset=[self.col_size])
        rho, p_rho = stats.spearmanr(data[self.col_i], data[self.col_size])
        result.update({"rho": rho, "rho_p": p_rho})
        print(f"Spearman correlation of I and final cell count: rho = {rho:.3f}, "
              f"{self.format_p(p_rho)}")

        if result["p"] < self.alpha:
            pairs = list(itertools.combinations(names, 2))
            if use_anova:
                print(f"\nSignificant difference (alpha = {self.alpha}). "
                      f"Pairwise Tukey HSD ({len(pairs)} pairs):")
                tukey = stats.tukey_hsd(*arrays)
                p_pairs = {(names[i], names[j]): tukey.pvalue[i, j] for i, j in
                           itertools.combinations(range(k), 2)}
            else:
                print(f"\nSignificant difference (alpha = {self.alpha}). "
                      f"Pairwise Mann-Whitney U, Bonferroni-corrected ({len(pairs)} pairs):")
                p_pairs = {(a, b): min(stats.mannwhitneyu(samples[a], samples[b]).pvalue
                                       * len(pairs), 1.0) for a, b in pairs}
            for (a, b), p in p_pairs.items():
                print(f"  {a} vs {b}: {self.format_p(p)}{'  *' if p < self.alpha else ''}")
            result["pairs"] = p_pairs
        else:
            print(f"\nNo significant difference in final cell count between the "
                  f"groups (alpha = {self.alpha}).")

        self.results["comparison"] = result
        return result

    # ---------------------------------------------------------------------
    def plot_boxplot(self, ax):
        """
        Boxplot of the final cell count for every immune strength. Extinct
        tumors (0 cells) are part of the boxes, and are shown as orange dots.
        The diamond is the group mean, the labels show how many tumors died out.

        Parameters:
            ax (Axes): the axis to draw on
        """

        rng       = np.random.default_rng(0)
        positions = np.arange(1, len(self.levels) + 1)
        groups    = [g for _, g in self.data.groupby(self.col_group, observed=True)]

        ax.boxplot([g[self.col_size].dropna().values for g in groups],
                   positions=positions, showmeans=True, widths=0.55,
                   showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=self.c_main, alpha=0.25, edgecolor=self.c_main),
                   medianprops=dict(color=self.c_text, linewidth=2),
                   whiskerprops=dict(color=self.c_muted),
                   capprops=dict(color=self.c_muted),
                   meanprops=dict(marker="D", markerfacecolor=self.c_text,
                                  markeredgecolor="white", markersize=7))

        # Every single simulation (jittered), extinct ones in a different color
        for pos, g in zip(positions, groups):
            x    = pos + rng.uniform(-0.2, 0.2, len(g))
            dead = g[self.col_extinct].values
            ax.scatter(x[~dead], g[self.col_size].values[~dead], s=12,
                       color=self.c_main, alpha=0.45, linewidths=0, zorder=3)
            ax.scatter(x[dead], g[self.col_size].values[dead], s=12,
                       color=self.c_extinct, alpha=0.7, linewidths=0, zorder=3)

        # Legend with proxy artists
        ax.scatter([], [], s=25, color=self.c_main, label="Surviving tumor")
        ax.scatter([], [], s=25, color=self.c_extinct, label="Extinct (0 cells)")
        ax.scatter([], [], s=40, marker="D", color=self.c_text, label="Group mean")
        ax.legend(frameon=False, labelcolor=self.c_muted, loc="upper right")

        labels = [f"I = {lvl}\nn = {len(g)}\n{int(g[self.col_extinct].sum())} extinct"
                  for lvl, g in zip(self.levels, groups)]
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)

        top = self.data[self.col_size].max()
        ax.set_ylim(-0.03 * top, top * 1.2)    # headroom for the test result and legend

        # Result of the main test in the corner
        comp = self.results.get("comparison")
        if comp:
            symbol = "F" if comp["test"] == "ANOVA" else "H"
            ax.text(0.01, 0.98,
                    f"{comp['test']}: {symbol} = {comp['stat']:.1f}, {self.format_p(comp['p'])}\n"
                    f"Spearman ρ = {comp['rho']:.2f}",
                    transform=ax.transAxes, va="top", ha="left",
                    fontsize=9, color=self.c_muted)

        self.style_axes(ax, "Final tumor size by immune strength",
                        "Immune strength (I)", "Tumor size (cells, extinct = 0)")

    # ---------------------------------------------------------------------
    def plot_survival_ratio(self, ax):
        """
        Dot plot of the ratio of surviving to extinct tumors for every immune
        strength, on a log axis (above the dashed line more tumors survived,
        below it more died out). The bars are Wilson confidence intervals of the
        survival chance, converted to the same ratio. A ratio cannot be drawn
        if no tumor died out (infinite, triangle at the top) or if all of them
        died out (zero, triangle at the bottom); the counts are written next to the dots.

        Parameters:
            ax (Axes): the axis to draw on
        """

        level = 1 - self.alpha
        rows  = []
        for lvl, (_, g) in zip(self.levels, self.data.groupby(self.col_group, observed=True)):
            dead  = int(g[self.col_extinct].sum())
            alive = len(g) - dead
            ci    = stats.binomtest(alive, len(g)).proportion_ci(
                        confidence_level=level, method="wilson")
            odds  = lambda p: p / (1 - p) if p < 1 else np.inf
            rows.append({"lvl": lvl, "alive": alive, "dead": dead,
                         "ratio": alive / dead if dead > 0 else np.inf,
                         "low": odds(ci.low), "high": odds(ci.high)})

        # Axis range from the values that can be drawn on a log axis
        drawable = [v for r in rows for v in (r["ratio"], r["low"], r["high"])
                    if 0 < v < np.inf]
        if not drawable:
            drawable = [1.0]
        y_min, y_max = min(drawable + [1.0]) / 1.8, max(drawable + [1.0]) * 1.8

        ax.axhline(1, color=self.c_muted, linestyle=":", linewidth=1.5)
        ax.text(0.01, 1, "equal numbers", transform=ax.get_yaxis_transform(),
                color=self.c_muted, fontsize=9, va="bottom", ha="left")

        for r in rows:
            x, ratio = r["lvl"], r["ratio"]
            if ratio == np.inf:                     # nobody died out
                ax.scatter(x, y_max / 1.25, s=70, marker="^", facecolor="white",
                           edgecolor=self.c_main, linewidth=1.8, zorder=3)
                y_text = y_max / 1.25
            elif ratio == 0:                        # everybody died out
                ax.scatter(x, y_min * 1.25, s=70, marker="v", facecolor="white",
                           edgecolor=self.c_extinct, linewidth=1.8, zorder=3)
                y_text = y_min * 1.25
            else:
                low  = min(max(r["low"], y_min), y_max)
                high = min(max(r["high"], y_min), y_max)
                ax.vlines(x, low, high, color=self.c_main, linewidth=2, alpha=0.5, zorder=2)
                ax.scatter(x, ratio, s=70, color=self.c_main, zorder=3)
                y_text = ratio
            ax.annotate(f"{r['alive']}:{r['dead']}", (x, y_text), xytext=(10, 0),
                        textcoords="offset points", va="center", fontsize=9,
                        color=self.c_muted)

        ax.scatter([], [], s=50, color=self.c_main, label="Surviving / extinct")
        ax.plot([], [], color=self.c_main, alpha=0.5, linewidth=2,
                label=f"{level:.0%} confidence interval")
        if any(r["ratio"] == np.inf for r in rows):
            ax.scatter([], [], s=50, marker="^", facecolor="white", edgecolor=self.c_main,
                       linewidth=1.8, label="No extinct tumors (ratio infinite)")
        if any(r["ratio"] == 0 for r in rows):
            ax.scatter([], [], s=50, marker="v", facecolor="white", edgecolor=self.c_extinct,
                       linewidth=1.8, label="All tumors extinct (ratio 0)")
        ax.legend(frameon=False, labelcolor=self.c_muted, loc="upper right")

        ax.set_yscale("log")
        ax.set_ylim(y_min, y_max)
        ax.set_xlim(self.levels[0] - 0.6, self.levels[-1] + 0.9)
        ax.set_xticks(self.levels)
        ax.set_xticklabels([f"I = {lvl}" for lvl in self.levels])
        self.style_axes(ax, "Surviving vs extinct tumors by immune strength",
                        "Immune strength (I)",
                        "Surviving / extinct tumors (log scale, labels = survived:extinct)")

    # ---------------------------------------------------------------------
    def make_figure(self, save_path=None):
        """
        Creates the figure with the boxplot and the survival ratio dot plot.

        Parameters:
            save_path (str, optional): file to save the figure to

        Returns:
            matplotlib.figure.Figure: the figure
        """

        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(17, 6.5),
                                      gridspec_kw={"width_ratios": [3, 2]})
        fig.patch.set_facecolor("#fcfcfb")
        for a in (ax, ax2):
            a.set_facecolor("#fcfcfb")

        self.plot_boxplot(ax)
        self.plot_survival_ratio(ax2)
        fig.suptitle(f"Tumor simulations with randomized immune strength "
                     f"(n = {len(self.data)})", fontsize=14, color=self.c_text)
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
        return fig

    # ---------------------------------------------------------------------
    def run(self, save_path="immune_analysis.png"):
        """
        Runs the whole analysis: prints the statistics and shows the figure.

        Parameters:
            save_path (str, optional): file to save the figure to
        """

        self.describe_groups()
        self.check_normality()
        self.test_extinction()
        self.compare_groups()
        self.make_figure(save_path)
        plt.show()


if __name__ == "__main__":
    file = sys.argv[1] if len(sys.argv) > 1 else "immune_dataset.xlsx"
    ImmuneStrengthAnalysis(file).run()