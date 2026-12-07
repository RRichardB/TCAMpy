import time
import random
import bisect
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from scipy.ndimage import binary_fill_holes, binary_closing, distance_transform_edt, label
from scipy.stats import skew, kurtosis
from skimage import measure
from functools import wraps
from tqdm import tqdm

class TModel3D:
    """
    Class for a 3D cellular automaton, modeling tumor growth.
    Basic version: only the base tumor rules (apoptosis, proliferation,
    migration, quiescence, stem/regular cells, contact inhibition).
    No immune system, mutations, animation, dashboard or machine learning yet.

    The field is a cube of side x side x side cells (10 um each), indexed as
    self.cancer[x, y, z]. Cells use the 26-cell (Moore) neighborhood, and the
    outermost layer of the field is never occupied (same as in the 2D model).

    Parameters:
        cycles (int): duration of the model given in hours
        side (int): the length of the side of field (10um)
        pmax (int): maximum proliferation potential of RTC
        PA (int): chance for apoptosis of RTC (in percent)
        CCT (int): cell cycle time of cells given in hours
        Dt (float): time step of the model given in days
        PS (int): STC - STC division chance (in percent)
        mu (int): the migration capacity of cancer cells
        ad (int): cell-cell adhesion strength (0-10)

    Example:
        model = TModel3D(300, 40, 20, 1, 24, 1/24, 25, 4, 0)
        model.run_model(plot=True, stats=True)
    """

    def __init__(self, cycles, side, pmax, PA, CCT, Dt, PS, mu, ad):
        # Simulation parameters
        self.cycles = cycles
        self.side   = side
        self.pmax   = pmax
        self.CCT    = CCT
        self.Dt     = Dt
        self.mu     = mu
        self.ad     = ad

        self.init_state()
        self.init_array()

        # Multiple models data
        self.stats = []
        self.runs  = []

        # Chances
        self.PM = 100 * mu/24 * (1-ad/10)
        self.PP = 24 * Dt/CCT * 100
        self.PA = PA
        self.PS = PS

    # ---------------------------------------------------------------------
    def init_state(self):
        """
        Creates the initial state with one STC in the middle of the cube.
        Also creates the lookup tables used to find neighbors quickly.
        """

        self.cancer = np.zeros((self.side, self.side, self.side))

        self.mod_cell(self.side//2, self.side//2, self.side//2, self.pmax+1)

        # Neighbor lookup tables (flat indices of the field)
        s = self.side
        d = np.array([-1, 0, 1])
        dx, dy, dz = np.meshgrid(d, d, d, indexing="ij")
        offsets = (dx * s * s + dy * s + dz).ravel()
        self._offsets = offsets[offsets != 0]      # the 26 neighbors

        inner = np.zeros((s, s, s), dtype=bool)
        inner[1:-1, 1:-1, 1:-1] = True             # outer layer is never used
        self._inner  = inner.ravel()
        self._coords = np.indices((s, s, s)).reshape(3, -1).T.astype(np.int32)

    # ---------------------------------------------------------------------
    def init_array(self):
        """
        Initializes/resets the arrays of statistical information.
        """

        # Tumor data
        self.stc_number, self.rtc_number = [], []
        # Shape data: filled volume, contour of the central slice, surface mesh
        self.fill, self.cont, self.surf = [], [], {}
        # Radius/volume/frames
        self.arad, self.volume, self.images = [], [], []
        # Cycles (0-based) where the surface mesh is saved for sphericity
        self.surf_cycles = {int(i) for i in
            np.linspace(self.cycles/3, self.cycles - 1, 6, dtype=int)[2:]}

    # ---------------------------------------------------------------------
    def find_tumor_cells(self, get_border: bool = True):
        """
        Saves the coordinates of tumor cells to self.tumor_cells.

        Parameters:
            get_border (bool): enables saving the shape information
                (filled tumor mask and the contour of the central XY slice).
        """

        # Tumor cell coords randomized
        coords = np.argwhere(self.cancer > 0)
        np.random.shuffle(coords)
        self.tumor_cells = coords

        # Find the tumor boundary (on the slice through the tumor center)
        if get_border:
            if len(coords) > 0:
                self.filled = binary_fill_holes(self.cancer > 0)
                zc = int(round(coords[:, 2].mean()))
                contours = measure.find_contours(
                    self.filled[:, :, zc].astype(float), level=0.5)
                contour = max(contours, key=len) if contours else np.empty((0, 2))
            else:
                self.filled = np.zeros(self.cancer.shape, dtype=bool)
                contour = np.empty((0, 2))
            self.cont.append(contour)

    # ---------------------------------------------------------------------
    def count_tumor_cells(self):
        """
        Saves the number of STCs/RTCs to self.stc_number/self.rtc_number.
        Call it after find_tumor_cells(get_border=True).
        """

        # Count RTC and STC
        stc_count = np.count_nonzero(self.cancer == self.pmax + 1)
        rtc_count = len(self.tumor_cells) - stc_count

        # Save the current number
        self.stc_number.append(stc_count)
        self.rtc_number.append(rtc_count)

        # Save volume and radius data (a cell is 10x10x10 um)
        tumor_volume = (stc_count + rtc_count) * 1000
        self.volume.append(tumor_volume)
        self.arad.append((3 * tumor_volume / (4 * np.pi)) ** (1/3) * 1000)

        # Save volume with cavities filled
        self.fill.append(np.count_nonzero(self.filled) * 1000)

        # Save the surface of the tumor at a few time points
        idx = len(self.stc_number) - 1
        if idx in self.surf_cycles:
            self.surf[idx] = self.get_surface(self.filled)

    # ---------------------------------------------------------------------
    def get_surface(self, filled):
        """
        Creates a triangle mesh of the tumor surface (marching cubes) and
        returns its area and enclosed volume. Only the largest connected part
        of the tumor is used, so cells that migrated away do not count
        (the 2D version also uses the largest contour only).

        Parameters:
            filled (np.array): boolean 3D mask of the tumor (holes filled)

        Returns:
            tuple: surface area (um2) and mesh volume (um3), NaN if no surface
        """

        # Keep the main tumor mass (26-connected)
        labels, count = label(filled, structure=np.ones((3, 3, 3)))
        if count > 1:
            sizes  = np.bincount(labels.ravel())[1:]
            filled = labels == (np.argmax(sizes) + 1)

        try:
            verts, faces, _, _ = measure.marching_cubes(
                filled.astype(float), level=0.5, spacing=(10, 10, 10))
        except (ValueError, RuntimeError):
            return np.nan, np.nan

        area = measure.mesh_surface_area(verts, faces)

        # Volume of the closed mesh from signed tetrahedra volumes
        tri = verts[faces]
        volume = abs(np.einsum("ij,ij->i", tri[:, 0],
                               np.cross(tri[:, 1], tri[:, 2])).sum()) / 6
        return area, volume

    # ---------------------------------------------------------------------
    def get_neighbours(self, x, y, z, neighbour_type):
        """
        Returns the neighboring coordinates of a given cell in a 3D NumPy array.

        Parameters:
            x, y, z (int): representing the coordinates of the cell
            neighbour_type (int): type of neighboring cells (1-2)
                1: empty, 2: tumor

        Returns:
            list: a list with the coords of the neighbouring cells
        """

        s = self.side

        # Fast way for the (usual) cells away from the outer layer: look up
        # the 26 neighbors through their flat indices
        if 1 <= x < s - 1 and 1 <= y < s - 1 and 1 <= z < s - 1:
            nb   = (x * s * s + y * s + z) + self._offsets
            vals = self.cancer.reshape(-1)[nb]

            match neighbour_type:
                case 1:  # Empty
                    mask = vals == 0
                case 2:  # Tumor
                    mask = vals > 0
                case _:
                    raise ValueError(f"Unknown neighbour type: {neighbour_type}")

            return self._coords[nb[mask & self._inner[nb]]].tolist()

        # General way (cells on the outer layer): cut out the neighborhood
        x0, x1 = max(1, x - 1), min(s - 1, x + 2)
        y0, y1 = max(1, y - 1), min(s - 1, y + 2)
        z0, z1 = max(1, z - 1), min(s - 1, z + 2)

        # Extract a view of the field
        view = self.cancer[x0:x1, y0:y1, z0:z1]

        match neighbour_type:
            case 1:  # Empty
                mask = view == 0
            case 2:  # Tumor
                mask = view > 0
            case _:
                raise ValueError(f"Unknown neighbour type: {neighbour_type}")

        matches = np.argwhere(mask)
        matches += [x0, y0, z0]

        is_center = ((matches[:, 0] == x) & (matches[:, 1] == y)
                     & (matches[:, 2] == z))
        return matches[~is_center].tolist()

    # ---------------------------------------------------------------------
    def cell_step(self, x, y, z, step_type, free_nb=None):
        """
        The function that makes a single cell do one of the following actions:
        prolif STC - STC, prolif STC - RTC, prolif RTC - RTC, migration (1-4).

        Parameters:
            x, y, z (int): representing the coordinates of the cell
            step_type (int): type of division or migration (1-4)
            free_nb (list): free neighbors of the cell (found if not given)
        """

        # Choose random target position
        if free_nb is None:
            free_nb = self.get_neighbours(x, y, z, 1)
        nx, ny, nz = random.choice(free_nb)

        match step_type:
            case 1:
                # Proliferation STC -> STC + STC
                self.cancer[nx, ny, nz] = self.pmax+1
            case 2:
                # Proliferation STC -> STC + RTC
                self.cancer[nx, ny, nz] = self.pmax
            case 3:
                # Proliferation RTC -> RTC + RTC
                self.cancer[x, y, z]    -= 1
                self.cancer[nx, ny, nz] = self.cancer[x, y, z]
            case 4:
                # Migration
                self.cancer[nx, ny, nz] = self.cancer[x, y, z]
                self.cancer[x, y, z]    = 0

    # ---------------------------------------------------------------------
    def get_chances(self):
        """
        Returns the cumulative action chances (apoptosis, proliferation,
        migration, quiescence) of the cell types, which are the same for every
        cell of a type in a cycle. STCs do not apoptose, and cells without
        free neighbors can neither proliferate nor migrate (contact
        inhibition). Quiescence fills up the remaining chance.

        Returns:
            dict: cumulative chances for (is_stc, has_free_neighbor) keys
        """

        chances = {}
        for is_stc in (False, True):
            for has_free in (False, True):
                probs = np.array([self.PA, self.PP, self.PM, 0], dtype=float)
                if is_stc:
                    probs[0] = 0
                if not has_free:
                    probs[1:3] = 0
                if probs.sum() <= 100:
                    probs[3] = 100 - probs.sum()
                probs /= probs.sum()
                chances[(is_stc, has_free)] = tuple(np.cumsum(probs)[:3])
        return chances

    # ---------------------------------------------------------------------
    def tumor_action(self):
        """
        This is the function that decides what action a cell will do.
        Either kills the cell or calls the 'cell_step' function.
        This function goes through every single cell in the field.
        """

        chances = self.get_chances()

        for x, y, z in self.tumor_cells.tolist():
            is_stc  = bool(self.cancer[x, y, z] == self.pmax + 1)
            free_nb = self.get_neighbours(x, y, z, 1)

            # Choose action
            choice = bisect.bisect_right(
                chances[(is_stc, bool(free_nb))], random.random())

            if choice == 0:    # apoptosis
                self.cancer[x, y, z] = 0

            elif choice == 1:  # proliferation
                if is_stc and random.random() < self.PS/100:
                    self.cell_step(x, y, z, 1, free_nb)   # STC-STC division
                elif is_stc:
                    self.cell_step(x, y, z, 2, free_nb)   # STC-RTC division
                else:
                    self.cell_step(x, y, z, 3, free_nb)   # RTC-RTC division

            elif choice == 2:  # migration
                self.cell_step(x, y, z, 4, free_nb)

    # ---------------------------------------------------------------------
    def animate(self, mode, cutaway: bool = True):
        """
        Creates and returns animation of the growth (3D view only).
        The frames only store the cells that are drawn (surface of the tumor),
        which keeps the memory usage low even for long simulations.

        Parameters:
            mode (int): create figure, save frame or display animation. (1-3)
            cutaway (bool): removes one octant to show the core of the tumor
                (only used when creating the figure, mode 1)

        Returns:
            FuncAnimation: the animation of the growth (optional)
        """

        if mode == 1:
            # Create the figure (separate window, 3D growth plot only)
            self.fig = plt.figure(figsize=(8, 7))
            self.ax  = self.fig.add_subplot(projection="3d")
            self._style_axes_3d(self.ax)
            self.ax.set_title(str(self.cycles) + " hour cell growth")
            self.hour_text = self.ax.text2D(0.03, 0.95, "", transform=self.ax.transAxes)

            # Colorbar with a fixed proliferation potential scale
            scale = plt.cm.ScalarMappable(
                norm=plt.Normalize(0, self.pmax + 1), cmap="viridis")
            self.fig.colorbar(scale, ax=self.ax, shrink=0.6, pad=0.1)

            # The cut stays at the starting position of the tumor
            self.anim_cut = None
            if cutaway:
                if len(self.tumor_cells) > 0:
                    center = np.round(self.tumor_cells.mean(axis=0)).astype(int)
                else:
                    center = np.full(3, self.side // 2)
                self.anim_cut = tuple(center + 1)
        elif mode == 2:
            # Save the current frame
            xs, ys, zs, vals = self._get_shell(self.cancer, self.anim_cut)
            self.images.append((xs.astype(np.int16), ys.astype(np.int16),
                                zs.astype(np.int16), vals.astype(np.float32)))
        elif mode == 3:
            # Display the animation
            self.scatter = None

            def update(i):
                xs, ys, zs, vals = self.images[i]
                if self.scatter is not None:
                    self.scatter.remove()
                self.scatter = self.ax.scatter(
                    xs, ys, zs, c=vals, cmap="viridis",
                    vmin=0, vmax=self.pmax + 1, marker="s",
                    s=(190 / self.side) ** 2, edgecolors="none",
                    depthshade=True)
                self.hour_text.set_text("Hour " + str(i + 1))
                return self.scatter, self.hour_text

            return animation.FuncAnimation(
                self.fig, update, frames=len(self.images), interval=50, blit=False)

    # ---------------------------------------------------------------------
    def save_field_to_excel(self, file_name):
        """
        Saves the current state of self.cancer to an excel file.
        Every z layer of the field is saved on a separate sheet.

        Parameters:
            file_name (str): name of the excel file
        """

        with pd.ExcelWriter(file_name) as writer:
            for z in range(self.side):
                pd.DataFrame(self.cancer[:, :, z]).to_excel(
                    writer, sheet_name=f"z{z}", index=False)

    # ---------------------------------------------------------------------
    def mod_cell(self, x, y, z, value):
        """
        Modifies cell value. (Create initial state before this!)

        Parameters:
            x, y, z (int): representing coordinates of the cell
            value (int): the new value at the given position
        """

        self.cancer[x, y, z] = value

    # ---------------------------------------------------------------------
    def get_prolif_potentials(self):
        """
        Returns a dictionary of proliferation potential numbers.

        Returns:
            dict: a dictionary of the proliferation potentials
        """

        nonzero_field  = np.array(self.cancer)[np.array(self.cancer) > 0]
        unique, counts = np.unique(nonzero_field, return_counts=True)
        prolif_potents = {}

        for i in range(1, self.pmax + 2):
            prolif_potents[i] = 0
        for val, count in zip(unique, counts):
            prolif_potents[int(val)] = count

        return prolif_potents

    # ---------------------------------------------------------------------
    def get_statistics(self):
        """
        Returns various statistical properties of the model.

        Returns:
            dict: a dictionary of the statistical properties
        """

        nonzero_field = self.cancer[self.cancer > 0]

        # Statistics
        if nonzero_field.size != 0:
            stats = {
                "Min":        nonzero_field.min(),
                "Max":        nonzero_field.max(),
                "Mean":       nonzero_field.mean(),
                "Std":        nonzero_field.std(),
                "Median":     np.median(nonzero_field),
                "Skew":       skew(nonzero_field.ravel()),
                "Kurtosis":   kurtosis(nonzero_field.ravel()),
                "Final STC":  self.stc_number[self.cycles-1],
                "Final RTC":  self.rtc_number[self.cycles-1],
                "Tumor Size": nonzero_field.size,
                "Confluence": nonzero_field.size/self.cancer.size*100,
            }

            # Calculate growth slope (um3/hour growth)
            t = np.arange(self.cycles)
            vslope, b = np.polyfit(t, self.volume, 1)
            rslope, b = np.polyfit(t, self.arad, 1)
            stats.update({
                "Volume slope (um3/h)": vslope,
                "Radius slope (nm/h)": rslope,
                })

            # Proliferation potentials
            stats.update(self.get_prolif_potentials())

            # Cell Numbers, volume, radius
            checkpoints = np.linspace(0, self.cycles - 1, int(self.cycles/10) + 1, dtype=int)
            for idx in checkpoints:
                hour = (idx + 1)
                stats[f"{hour}h_STC"] = self.stc_number[idx]
                stats[f"{hour}h_RTC"] = self.rtc_number[idx]
                stats[f"{hour}h_vol"] = self.volume[idx]
                stats[f"{hour}h_arad"] = self.arad[idx]

            # Sphericity: pi^(1/3) * (6V)^(2/3) / A  (1 for a perfect sphere)
            self.sphericities = []
            indices = np.linspace(len(self.cont)/3, len(self.cont) - 1, 6, dtype=int)
            indices = indices[2:]

            for i in indices:
                A, V = self.surf.get(i, (np.nan, np.nan))
                if A > 0:
                    S = np.pi ** (1/3) * (6 * V) ** (2/3) / A
                else:
                    S = np.nan
                self.sphericities.append(S)

            valid = [s for s in self.sphericities if not np.isnan(s)]
            stats.update({
                "Sphericity": sum(valid)/len(valid) if valid else np.nan,
            })

        else: stats = {
            "Tumor Size": 0,
            "Confluence": 0,
            "Status": "Extinct"
            }
        return stats

    # ---------------------------------------------------------------------
    def save_statistics(self, file_name):
        """
        Saves various statistical properties of the model to an excel file.

        Parameters:
            file_name (str): name of the excel file
        """

        stats_dict = self.get_statistics()
        df = pd.DataFrame([stats_dict])
        df.to_excel(file_name, index=False)

    # ---------------------------------------------------------------------
    def measure_runtime(func):
        # Decorator to measure completion time
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result     = func(*args, **kwargs)
            end_time   = time.time()
            runtime    = end_time - start_time
            print("Model completion time (s): " + str(runtime))
            return result
        return wrapper

    # ---------------------------------------------------------------------
    @measure_runtime
    def run_model(self, plot, animate, stats, cutaway: bool = True):
        """
        The function that runs a single entire simulation.
        The simulation starts from the current state of self.cancer
        (call init_state() to start again from a single STC).
        For animation matplotlib backend cannot be inline!

        Parameters:
            plot (bool): set to true to display the plots of the model
            animate (bool): set to true to enable matplotlib animation
            stats (bool): set to true to print statistics of the model
            cutaway (bool): removes one octant of the 3D views (plot and
                animation) to show the core of the tumor
        """

        # Create initial state
        self.find_tumor_cells(get_border = False)
        self.init_array()

        if animate: self.animate(1, cutaway)

        # Growth loop
        for c in tqdm(range(self.cycles), desc="Running simulation..."):
            self.tumor_action()
            self.find_tumor_cells()
            self.count_tumor_cells()
            if animate: self.animate(2)

        # Store the results
        self.store_model()

        # Output settings
        if plot:
            self.plot_run(len(self.runs), cutaway=cutaway)
        if animate:
            self.ani = self.animate(3)
            # self.ani.save("growth3d.gif", writer="pillow")
        if stats:
            df = pd.DataFrame(self.stats)
            base_cols = self.separate_columns(df)[0]
            print(df[base_cols])

    # ---------------------------------------------------------------------
    @measure_runtime
    def run_multimodel(self, count, init_field, plot, stats):
        """
        Runs the model multiple times and returns a DataFrame of statistics.

        Parameters:
            count (int): number of times to run the simulation
            init_field (np.array): custom initial 3D state of field/run
                (None: a single STC in the middle)
            plot (bool): set to true to display the plots of the model
            stats (bool): set to true to print statistics of the model

        Returns:
            pd.DataFrame: collected statistics from each run
        """

        if init_field is None:
            self.init_state()
            init_field = self.cancer

        run_stats = []

        for i in range(count):
            self.cancer = init_field.copy()
            self.run_model(plot = False, animate = False, stats = False)
            run_stats.append(self.get_statistics())
        all_stats = pd.DataFrame(run_stats)

        if plot:
            self.plot_averages(all_stats)
        if stats:
            base_cols = self.separate_columns(all_stats)[0]
            print(all_stats[base_cols])

        return all_stats

    # ---------------------------------------------------------------------
    def store_model(self):
        """
        Stores the results of the previous model executions.
        """

        result = {}

        result["cancer"] = self.cancer.copy()
        result["volume"] = self.volume
        result["arad"]   = self.arad
        result["stc"]    = self.stc_number
        result["rtc"]    = self.rtc_number
        result["con"]    = self.cont
        result["pp"]     = list(self.get_prolif_potentials().values())

        # Stores data for plotting
        self.runs.append(result)

        # Stores data for statistics
        self.stats.append(self.get_statistics())

    # ---------------------------------------------------------------------
    def separate_columns(self, data):
        """
        Separates the statistics DataFrame columns into logical groups:
        base stats, STC, RTC counts, volume/radius data and pp values.

        Parameters:
            data (pd.DataFrame): Your data in a pandas dataframe format

        Returns:
            tuple of list[str]: A tuple containing 6 lists of column names:
                - base: Columns with general statistical properties
                - stc:  Columns with STC counts at each time point
                - rtc:  Columns with RTC counts at each time point
                - pp:   Columns for proliferation potential values
                - vol:  Columns with volume data at each time point
                - arad: Columns with radius data at each time point
        """

        base = [col for col in data.columns if not str(col).isdigit()
                and "_STC" not in str(col) and "_RTC" not in str(col)
                and "_vol" not in str(col) and "_arad" not in str(col)]
        stc  = sorted([col for col in data.columns if "_STC" in str(col)],
                      key=lambda x: int(str(x).split("h")[0]))
        rtc  = sorted([col for col in data.columns if "_RTC" in str(col)],
                      key=lambda x: int(str(x).split("h")[0]))
        vol  = sorted([col for col in data.columns if "_vol" in str(col)],
                      key=lambda x: int(str(x).split("h")[0]))
        arad = sorted([col for col in data.columns if "_arad" in str(col)],
                      key=lambda x: int(str(x).split("h")[0]))
        pp   = sorted([col for col in data.columns if isinstance(col, int)])

        return base, stc, rtc, pp, vol, arad

    # ---------------------------------------------------------------------
    def plot_run(self, run: int, boundaries: int = 5, cutaway: bool = True):
        """
        Creates the 3D tumor view, the central cross-sections (XY, XZ, YZ),
        growth and cell number plots, proliferation potential histogram and
        the tumor boundaries at different times (central XY slice).

        Parameters:
            run (int): which model execution to plot
            boundaries (int): number of boundaries to plot
            cutaway (bool): removes one octant of the 3D view to show the core

        Returns:
            matplotlib.figure.Figure: the generated plots of the specific run
        """

        data   = self.runs[run-1]
        cancer = data["cancer"]
        vmax   = self.pmax + 1

        # Center of the tumor (for the slices and the cutaway)
        alive = np.argwhere(cancer > 0)
        if len(alive) > 0:
            cx, cy, cz = np.round(alive.mean(axis=0)).astype(int)
        else:
            cx = cy = cz = self.side // 2

        # Create the figue and axes
        fig = plt.figure(figsize=(24, 11), layout="constrained")
        gs  = fig.add_gridspec(2, 4)
        ax_3d = fig.add_subplot(gs[0, 0], projection="3d")
        ax_xy = fig.add_subplot(gs[0, 1])
        ax_xz = fig.add_subplot(gs[0, 2])
        ax_yz = fig.add_subplot(gs[0, 3])
        ax_n  = fig.add_subplot(gs[1, 0])
        ax_g  = fig.add_subplot(gs[1, 1])
        ax_pp = fig.add_subplot(gs[1, 2])
        ax_b  = fig.add_subplot(gs[1, 3])

        # Plot the 3D tumor
        self._draw_tumor_3d(fig, ax_3d, cancer, cutaway)

        # Plot the central cross-sections (x/y/z on horizontal/vertical axes)
        slices = [
            (ax_xy, cancer[:, :, cz].T, f"XY slice (z = {cz})", "X", "Y"),
            (ax_xz, cancer[:, cy, :].T, f"XZ slice (y = {cy})", "X", "Z"),
            (ax_yz, cancer[cx, :, :].T, f"YZ slice (x = {cx})", "Y", "Z"),
        ]
        for ax, img, title, lab_x, lab_y in slices:
            im = ax.imshow(img, origin="lower", vmin=0, vmax=vmax)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(title)
            ax.set_xlabel(lab_x + " (10 um)")
            ax.set_ylabel(lab_y + " (10 um)")

        # Plot cell numbers
        ax_n.plot(data["stc"], 'C1', label='STC')
        ax_n.plot(data["rtc"], 'C2', label='RTC')
        ax_n.legend()
        ax_n.set_title("Cell count")
        ax_n.set_xlabel("Time (h)")
        ax_n.set_ylabel("Cell numbers")

        # Plot volume and radius (separate y axes, very different scales)
        l1 = ax_g.plot(data["volume"], 'C4', label='volume (um3)')
        ax_g2 = ax_g.twinx()
        l2 = ax_g2.plot(data["arad"], 'C6', label='radius (nm)')
        ax_g.legend(l1 + l2, [l.get_label() for l in l1 + l2])
        ax_g.set_title("Growth stats")
        ax_g.set_xlabel("Time (h)")
        ax_g.set_ylabel("Volume (um3)")
        ax_g2.set_ylabel("Radius (nm)")

        # Plot ploriferation potentials
        ax_pp.bar(range(1, self.pmax + 2), data["pp"], edgecolor='black')
        ax_pp.set_title("Final PP values")
        ax_pp.set_xlabel("Proliferation potentials")
        ax_pp.set_ylabel("Number of appearance")

        # Plot tumor boundaries (central XY slice) from 1/3 of the run
        con = data["con"]
        indices = np.linspace(len(con)/3, len(con) - 1, boundaries, dtype=int)
        cmap = plt.get_cmap("plasma")
        for k, i in enumerate(indices):
            if len(con[i]) == 0:
                continue
            ax_b.plot(con[i][:, 0], con[i][:, 1], linewidth=1.2,
                      color=cmap(0.85 * k / max(1, len(indices) - 1)),
                      label=f"{i + 1} h")
        ax_b.set_xlim(0, self.side)
        ax_b.set_ylim(0, self.side)
        ax_b.set_aspect("equal")
        ax_b.legend(loc="upper right")
        ax_b.set_title("Tumor Contour Map (XY slice)")
        ax_b.set_xlabel("X (10 um)")
        ax_b.set_ylabel("Y (10 um)")

        fig.suptitle("Simulation " + str(run) + " Results", fontsize = 16)
        return fig

    # ---------------------------------------------------------------------
    def _draw_tumor_3d(self, fig, ax, cancer, cutaway=True):
        """
        Draws the cells of the tumor on a 3D axis, colored by proliferation
        potential. Only the cells near the surface of the tumor (and near the
        cut) are drawn, which keeps big tumors fast to render and makes the
        cutaway show the inside of the tumor.

        Parameters:
            fig (Figure): figure of the axis (needed for the colorbar)
            ax (Axes3D): 3D axis to draw on
            cancer (np.array): 3D array of the tumor
            cutaway (bool): removes one octant to show the core of the tumor
        """

        # The cut starts at the center of the tumor
        cut = None
        if cutaway and (cancer > 0).any():
            cut = tuple(np.round(np.argwhere(cancer > 0).mean(axis=0)).astype(int))

        xs, ys, zs, vals = self._get_shell(cancer, cut)

        if len(xs) > 0:
            sc = ax.scatter(xs, ys, zs, c=vals, cmap="viridis",
                            vmin=0, vmax=self.pmax + 1, marker="s",
                            s=(190 / self.side) ** 2, edgecolors="none",
                            depthshade=True)
            fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)

        self._style_axes_3d(ax)
        ax.set_title(str(self.cycles) + "h cell growth")

    # ---------------------------------------------------------------------
    def _style_axes_3d(self, ax):
        """
        Sets the limits, proportions, view angle and labels of a 3D axis.

        Parameters:
            ax (Axes3D): 3D axis to set up
        """

        ax.set_xlim(0, self.side)
        ax.set_ylim(0, self.side)
        ax.set_zlim(0, self.side)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=32, azim=45)
        ax.set_xlabel("X (10 um)")
        ax.set_ylabel("Y (10 um)")
        ax.set_zlabel("Z (10 um)")

    # ---------------------------------------------------------------------
    def _get_shell(self, cancer, cut=None):
        """
        Finds the cells to draw in the 3D view: the living cells within ~2
        cells of the surface of the tumor body (and of the cut). Cells deeper
        inside are hidden anyway, so skipping them keeps big tumors fast to
        render, and with a cut the inside of the tumor becomes visible.
        Works on the bounding box of the tumor, so early (small) tumors are
        processed quickly.

        Parameters:
            cancer (np.array): 3D array of the tumor
            cut (tuple): (x, y, z) where the removed octant starts,
                None for no cut

        Returns:
            tuple: x, y, z coordinates and PP values of the cells to draw
        """

        coords = np.argwhere(cancer > 0)
        if len(coords) == 0:
            empty = np.empty(0, dtype=int)
            return empty, empty, empty, np.empty(0)

        # Bounding box of the tumor with an empty margin around it
        lo  = np.maximum(coords.min(axis=0) - 4, 0)
        hi  = np.minimum(coords.max(axis=0) + 5, self.side)
        box = cancer[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        alive = box > 0

        # Smooth solid body of the tumor (closes the gaps between cells)
        solid = binary_closing(alive, structure=np.ones((3, 3, 3)), iterations=2)
        solid = binary_fill_holes(solid) | alive

        if cut is not None:
            cx, cy, cz = np.maximum(np.array(cut) - lo, 0)
            solid[cx:, cy:, cz:] = False

        # Cells within ~2 cells of the surface of the body (or the cut)
        visible = alive & solid & (distance_transform_edt(solid) <= 2.5)
        xs, ys, zs = np.nonzero(visible)

        return xs + lo[0], ys + lo[1], zs + lo[2], box[visible]

    # ---------------------------------------------------------------------
    def plot_averages(self, data):
        """
        The function that plots the averages of multiple model results.
        Works with the results of the 'run_multimodel' function.

        Parameters:
            data (pd.DataFrame): Your data in a pandas dataframe format

        Returns:
            matplotlib.figure.Figure: The plots of the averages with SD values
        """

        base_cols, stc_cols, rtc_cols, pp_cols, vol_cols, arad_cols = self.separate_columns(data)

        # Cell and PP data
        avg_stc = data[stc_cols].mean()
        std_stc = data[stc_cols].std()
        avg_rtc = data[rtc_cols].mean()
        std_rtc = data[rtc_cols].std()
        avg_pp  = data[pp_cols].mean()
        std_pp  = data[pp_cols].std()

        # Volume and radius data
        avg_vol  = data[vol_cols].mean()
        std_vol  = data[vol_cols].std()
        avg_arad = data[arad_cols].mean()
        std_arad = data[arad_cols].std()

        fig, [ax1, ax2, ax3] = plt.subplots(1, 3, figsize=(18, 5))
        timepoints = np.linspace(0, self.cycles - 1, int(self.cycles/10) + 1)

        # Plot cell numbers
        ax1.plot(timepoints, avg_stc, label='STC', color='C1')
        ax1.fill_between(timepoints, avg_stc - std_stc, avg_stc + std_stc,
                         color='C1', alpha=0.3)
        ax1.plot(timepoints, avg_rtc, label='RTC', color='C2')
        ax1.fill_between(timepoints, avg_rtc - std_rtc, avg_rtc + std_rtc,
                         color='C2', alpha=0.3)

        ax1.set_title("Average Tumor Cell Count")
        ax1.set_xlabel("Model Time (hours)")
        ax1.set_ylabel("Number of Cells")
        ax1.legend()

        # Plot volume and radius (separate y axes, very different scales)
        l1 = ax2.plot(timepoints, avg_vol, label='volume (um3)', color='C4')
        ax2.fill_between(timepoints, avg_vol - std_vol, avg_vol + std_vol,
                         color='C4', alpha=0.3)
        ax2b = ax2.twinx()
        l2 = ax2b.plot(timepoints, avg_arad, label='radius (nm)', color='C6')
        ax2b.fill_between(timepoints, avg_arad - std_arad, avg_arad + std_arad,
                          color='C6', alpha=0.3)

        ax2.set_title("Average Volume and Radius")
        ax2.set_xlabel("Model Time (hours)")
        ax2.set_ylabel("Volume (um3)")
        ax2b.set_ylabel("Radius (nm)")
        ax2.legend(l1 + l2, [l.get_label() for l in l1 + l2])

        # Plot PP values
        ax3.bar(pp_cols, avg_pp, yerr=std_pp, capsize=5, edgecolor='black')
        ax3.set_title("Average Proliferation Potential Distribution")
        ax3.set_xlabel("Proliferation Potential")
        ax3.set_ylabel("Average Count")

        fig.suptitle("Averages of " + str(len(data)) + " Models", fontsize = 16)
        fig.tight_layout()
        return fig

if __name__ == "__main__":
    model = TModel3D(480, 50, 15, 1, 24, 1/24, 25, 4, 0)
    model.run_model(plot=True, animate=True, stats=True)