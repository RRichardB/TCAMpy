import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats


class TSizeStats:
    """
    Class for the statistical analysis of the final tumor sizes of many
    simulations. Reads the results from an excel file, converts the cell
    counts to tumor area, calculates the statistics and plots histograms.

    Parameters:
        file_name (str): name of the excel file with the simulation results
        column (str): name of the column with the tumor size (cell count)
        cell_width (float): width of one cell given in um
        confidence (float): confidence level of the interval of the mean
    """

    def __init__(self, file_name, column="Tumor Size", cell_width=10, confidence=0.95):
        self.file_name  = file_name
        self.column     = column
        self.cell_width = cell_width
        self.confidence = confidence

        self.cells     = None   # final tumor sizes (cells)
        self.area      = None   # final tumor areas (um2)
        self.n_dropped = 0      # empty rows that were skipped
        self.table     = None   # statistics table
        self.normality = None   # normality test results

    # ---------------------------------------------------------------------
    def load_data(self):
        """
        Reads the tumor size column of the excel file to self.cells.
        Zeros (extinct tumors) are kept, only empty cells are skipped.

        Returns:
            np.array: the tumor sizes (cells) of every simulation
        """

        df = pd.read_excel(self.file_name)

        if self.column not in df.columns:
            raise KeyError(f"Column '{self.column}' not found in {self.file_name}. "
                           f"Columns: {[str(c) for c in df.columns[:20]]} ...")

        values = pd.to_numeric(df[self.column], errors="coerce").dropna()
        self.n_dropped = len(df) - len(values)
        self.cells     = values.to_numpy(dtype=float)

        return self.cells

    # ---------------------------------------------------------------------
    def calculate_area(self):
        """
        Calculates the area of the tumors to self.area. Every cell is a
        square with a side of 'cell_width' um, so area (um2) = cells * width^2.
        (Same as the '_area' columns of the model statistics.)

        Returns:
            np.array: the tumor areas (um2) of every simulation
        """

        self.area = self.cells * self.cell_width ** 2

        return self.area

    # ---------------------------------------------------------------------
    def summarize(self, values):
        """
        Calculates the descriptive statistics of an array of values.
        SD is the sample SD (n-1), the CI of the mean uses the t-distribution.
        The percentiles show the range holding the middle 95% of simulations.

        Parameters:
            values (np.array): the values to describe

        Returns:
            dict: the statistics
        """

        n = len(values)
        if n < 2:
            raise ValueError("At least 2 simulations are needed for SD and CI.")

        conf = self.confidence * 100
        mean = values.mean()
        sd   = values.std(ddof=1)
        sem  = sd / np.sqrt(n)

        ci_low, ci_high = stats.t.interval(self.confidence, df=n - 1, loc=mean, scale=sem)
        p_low, p_high   = np.percentile(values, [(100 - conf) / 2, (100 + conf) / 2])

        return {
            "Mean":                   mean,
            "SD":                     sd,
            "SEM":                    sem,
            f"{conf:g}% CI of mean (lower)": ci_low,
            f"{conf:g}% CI of mean (upper)": ci_high,
            "Median":                 np.median(values),
            "Min":                    values.min(),
            "Max":                    values.max(),
            f"{(100 - conf) / 2:g}th percentile":  p_low,
            f"{(100 + conf) / 2:g}th percentile": p_high,
        }

    # ---------------------------------------------------------------------
    def calculate_statistics(self):
        """
        Calculates the statistics of the tumor size (cells) and of the
        tumor area (um2 and mm2) to self.table.

        Returns:
            pd.DataFrame: statistics in rows, cells/area in columns
        """

        cell_stats = self.summarize(self.cells)
        area_stats = self.summarize(self.area)

        self.table = pd.DataFrame({
            "Cells":      cell_stats,
            "Area (um2)": area_stats,
        })
        self.table["Area (mm2)"] = self.table["Area (um2)"] / 1e6

        return self.table

    # ---------------------------------------------------------------------
    def print_statistics(self):
        """
        Prints the statistics table with the number of simulations.
        """

        n    = len(self.cells)
        zero = np.count_nonzero(self.cells == 0)

        print(f"\nFinal tumor size of {n} simulations "
              f"({zero} extinct = 0 cells, {zero / n * 100:.1f}%), "
              f"cell width = {self.cell_width:g} um\n")
        if self.n_dropped:
            print(f"Note: {self.n_dropped} empty rows were skipped.\n")

        print(self.table.to_string(formatters={
            "Cells":      "{:,.2f}".format,
            "Area (um2)": "{:,.1f}".format,
            "Area (mm2)": "{:.5f}".format,
        }))
        print(f"\nSD: sample SD (n-1). CI: {self.confidence * 100:g}% confidence "
              f"interval of the mean (t-distribution).")
        print(f"Percentiles: range of the middle {self.confidence * 100:g}% "
              f"of the simulations.\n")

    # ---------------------------------------------------------------------
    def test_normality(self):
        """
        Tests if the tumor sizes are normally distributed with the
        Shapiro-Wilk test and the D'Agostino-Pearson test (based on skewness
        and kurtosis). The tests are done on all simulations and, if there are
        extinct tumors, also without them. The area is a linear scaling of the
        cell count, so it gives the same test results.

        Returns:
            pd.DataFrame: test statistics and p-values, one row per dataset
        """

        alpha = 1 - self.confidence

        datasets = {"All simulations": self.cells}
        if np.any(self.cells == 0):
            datasets["Excluding extinct"] = self.cells[self.cells > 0]

        rows = {}
        for name, values in datasets.items():
            w, p_sw = stats.shapiro(values)
            k2, p_dp = stats.normaltest(values)

            rows[name] = {
                "n":                  len(values),
                "Skewness":           stats.skew(values),
                "Excess kurtosis":    stats.kurtosis(values),
                "Shapiro-Wilk W":     w,
                "Shapiro-Wilk p":     p_sw,
                "D'Agostino K2":      k2,
                "D'Agostino p":       p_dp,
                "Normality rejected": "Yes" if min(p_sw, p_dp) < alpha else "No",
            }

        self.normality = pd.DataFrame.from_dict(rows, orient="index")

        return self.normality

    # ---------------------------------------------------------------------
    def print_normality(self):
        """
        Prints the results of the normality tests.
        """

        alpha = 1 - self.confidence

        print(f"Normality tests of the tumor size (alpha = {alpha:g})\n")
        print(self.normality.to_string(formatters={
            "n":               "{:,.0f}".format,
            "Skewness":        "{:.3f}".format,
            "Excess kurtosis": "{:.3f}".format,
            "Shapiro-Wilk W":  "{:.4f}".format,
            "Shapiro-Wilk p":  "{:.2e}".format,
            "D'Agostino K2":   "{:.2f}".format,
            "D'Agostino p":    "{:.2e}".format,
        }))
        print(f"\nH0: the data is normally distributed. Rejected if either "
              f"p-value is below {alpha:g}.")
        print("A normal distribution has skewness = 0 and excess kurtosis = 0.\n")

    # ---------------------------------------------------------------------
    def plot_histograms(self, bins=40):
        """
        Plots the histogram of the tumor size (cells) and of the tumor
        area (um2) on one figure. Both use the same bins, so the shapes
        are identical. The mean and its confidence interval are marked.

        Parameters:
            bins (int): number of histogram bins

        Returns:
            matplotlib.figure.Figure: the figure with the two histograms
        """

        # Create the figure and axes
        fig, axs = plt.subplots(1, 2, figsize=(14, 5))

        # Same bins for both plots (starting at 0, where extinct tumors are)
        edges = np.linspace(0, self.cells.max(), bins + 1)

        panels = [
            (axs[0], self.cells, edges,                        "C0",
             "Tumor size (cells)",  "Final Tumor Size",  "Cells",      "{:,.1f}"),
            (axs[1], self.area,  edges * self.cell_width ** 2, "C4",
             "Tumor area (um2)",    "Final Tumor Area",  "Area (um2)", "{:,.0f}"),
        ]

        for ax, values, bin_edges, color, xlabel, title, col, fmt in panels:
            ax.hist(values, bins=bin_edges, color=color, edgecolor="black")

            # Mean and confidence interval of the mean
            mean = self.table.loc["Mean", col]
            low  = self.table.loc[f"{self.confidence * 100:g}% CI of mean (lower)", col]
            high = self.table.loc[f"{self.confidence * 100:g}% CI of mean (upper)", col]
            ax.axvspan(low, high, color="C3", alpha=0.3)
            ax.axvline(mean, color="C3", linestyle="--", linewidth=2,
                       label=f"Mean = {fmt.format(mean)}\n"
                             f"{self.confidence * 100:g}% CI: "
                             f"{fmt.format(low)} - {fmt.format(high)}")

            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Number of simulations")
            ax.legend()

        fig.suptitle(f"Histograms of {len(self.cells)} Simulations", fontsize=16)
        fig.tight_layout()

        return fig

    # ---------------------------------------------------------------------
    def run(self, bins=40, save_as=None):
        """
        Runs the whole analysis: reads the file, calculates the area and the
        statistics, prints them and shows the histograms.

        Parameters:
            bins (int): number of histogram bins
            save_as (str): file name to save the figure to (optional)
        """

        self.load_data()
        self.calculate_area()
        self.calculate_statistics()
        self.print_statistics()
        self.test_normality()
        self.print_normality()

        fig = self.plot_histograms(bins)
        if save_as:
            fig.savefig(save_as, dpi=150, bbox_inches="tight")
        plt.show()


if __name__ == "__main__":
    TSizeStats(sys.argv[1] if len(sys.argv) > 1 else "simulations.xlsx").run()