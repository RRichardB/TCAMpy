Usage
=====
After you installed TCAMpy and it's dependencies you can start using the model. First, you import the module, then create a 'TModel' class, like this:

.. code-block:: python

    import TCAMpy as tcam

    M = tcam.TModel(480, 75, 20, 1, 24, 1/24, 25, 4, 0, 2, 5)

The 'TModel' class takes a number of parameters. These determine the area, the different probabilities as well as the duration
of the model. See :ref:`api_docs` for further details about them, or the pdf files in the repository (https://github.com/RRichardB/TCAMpy/tree/main/docs). After you've created the class with the parameters of your
choice, you can simply run the entire model with one command:

.. code-block:: python

    M.run_model(plot = True, animate = False, stats = True)

This function automatically runs a single simulation. If 'plot' is set to True, the output includes multiple plots:
a heatmap of the final colony, cell number, area, and radius line charts, a histogram of the final proliferation potentails, a mutation map, and a tumor boundary map.
If the 'stats' parameter is set to True, various statistical properties of the model will be printed about the field and the cells. If 'animate' is set to True, the
function returns an animation of the growth. Note that animation does not work while using 'inline' backend. You must change the backend first.

You can also modifiy the initial state by calling the following functions before running the model:

.. code-block:: python

    M.mod_cell(x, y, value)   # OR: M.cancer[y][x] = value

The 'mod_cell()' modifies the value of the cell at the (x, y) coordinates. For example, if you want to add another STC at (10,20),
use this command with x = 10, y = 20 and value = M.pmax + 1.

You can change the initial state as much as you'd like before running the model. You can remove the automatically created STC by changing it's value to 0.
(You don't need to call this function if you don't want to modifiy the initial state, running the model creates a basic initial state, if you didn't define one before.)

You don't have to use this function to define a unique initial state; you can just make 'M.cancer' equal to a predefined numpy array or simply change it's value at a certain coordinate.
Be careful to not put cells to the edge of the area. Here is a complete example of a custom initial state, where the diagonal is filled with STCs (except on the edge).

.. code-block:: python

    import TCAMpy as tcam
    import numpy as np

    M = tcam.TModel(480, 75, 20, 1, 24, 1/24, 25, 4, 0, 2, 5)

    M.cancer = (M.pmax+1) * np.eye(M.side)

    M.mod_cell(0, 0, 0)
    M.mod_cell(M.side-1, M.side-1, 0)

    M.run_model(plot = True, animate = False, stats = True)

You can run multiple models using the 'run_multimodel()' function. You must specifiy how many models you'd like to run, and what initial state you'd
like to use for them as a numpy array. (If you want to stick with the default initial state just say 'M.cancer' without modifying it or give an empty numpy array.)
You can change 'M.cancer' or give a completely different numpy array as a parameter, if you want a different initial state. This function returns the results
as a pandas dataframe. Plot the averages with standard deviations by setting 'plot' to True and print the dataframe by setting 'stats' to True.

.. code-block:: python

    stats = M.run_multimodel(5, M.cancer, plot = True, stats = True)

Y can plot every individual model execution (after running 'run_model()' or 'run_multimodel()')
even if plotting was not enabled, because the data necessary for plotting is saved during every execution to M.runs.

.. code-block:: python

    # To plot execution number i of the model (i starts from 1 not from 0)
    M.plot_run(i)

    # Plot last execution:
    M.plot_run(len(M.runs))

    # To plot every previous execution
    for i in range(len(M.runs)):
        M.plot_run(i+1)

    # To clear previous execution data:
    M.runs = []

If you'd like to use this model on a graphical interface, you can create a streamlit dashboard (after creating model):

.. code-block:: python

    D = tcam.TDashboard(M)
    D.run_dashboard()

You will need to run the file containing this cod in your command line with streamlit. (If you are not in the directory of the file, define the path as well!)

.. code-block:: console

  streamlit run file_path.py

A dashboard will be created, where you have full control over the model. You can set the parameters using the sliders, run the model, view plots as well as statistics.
This dashboard can be used online with Streamlit Community Cloud, without any coding: https://tcampy.streamlit.app/

To use ML features provided by the module write the following code:

.. code-block:: python

    ml = tcam.TML(M)
    
    # Select parameters to randomize and ranges
    randomize = {
        "pmax": (15, 20),
        "PA":   (1, 3),
        "CCT":  (12, 48),
        "PS":   (10, 75),
        "mu":   (2, 10),
        "ad":   (0, 10),
        "M":    (0, 10),
        "I":    (0, 5),
    }
    
    # Generate dataset with randomized parameters
    df = ml.generate_dataset(
        n=50,
        random_params=randomize,
        output_file="ml_dataset.csv"
    )
    
    # Train a model
    model, metrics = ml.train_predictor("ml_dataset.csv", "Tumor size")
    
    new_params = [480, 75, 15, 1, 24, 1/24, 40, 4, 5, 3, 10]
    print ("Predicted Attribute: ", ml.predict_new(new_params))

You also have access to commands to save results (the field or the statistics) to an excel file, or create your own run function/loop by individually accessing cycles and cells. For details on those functions check the API Documentation.
