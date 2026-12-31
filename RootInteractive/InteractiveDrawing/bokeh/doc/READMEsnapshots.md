# Snapshots: save the state of a page, continue later, replay what you did

A **snapshot** (or saved state) is a name for the values of all controls of a page: ranges, menus, sliders, the text query and the small
buttons for missing values. It holds no picture and no data. When you choose a state, the figures are calculated again.

**Try it first.** This command writes one HTML file with emulated data; open it in a browser:

```bash
python3 -m RootInteractive.tutorial.bokehDraw.facet_grid_and_snapshots my_dashboard.html
```

## 1. Switch it on

One option of `bokehDrawSA.fromArray`. The page gets one more control tab, **Snapshots**.

```python
import numpy as np, pandas as pd
from RootInteractive.InteractiveDrawing.bokeh.bokehDrawSA import bokehDrawSA

df = pd.DataFrame(np.random.default_rng(1).normal(size=(10000, 3)), columns=["A", "B", "C"])
page = bokehDrawSA.fromArray(
    df, None,
    [[["A"], ["B"], {"visualization_type": "scatter"}], [["bin_center"], ["bin_count"], {"source": "hC"}]],
    [["range", ["A"]], ["range", ["B"]], ["spinner", ["nBins"], {"name": "nBins"}]],
    layout=[[0, 1]], widgetLayout={"Selection": [[0, 1]], "Parameters": [[2]]},
    histogramArray=[{"name": "hC", "variables": ["C"], "nbins": "nBins", "range": [-4, 4]}],
    parameterArray=[{"name": "nBins", "value": 20, "range": [2, 100]}],
    snapshots=True)
```

## 2. Use it in the browser

| I want to | Do this in the tab Snapshots |
|---|---|
| save what I see | write a name, press **Save** |
| go back to it | click its name; **start** is the state in the code of the page |
| open the page in my state tomorrow | choose the state, press **Make default** |
| send the page with my states to a colleague | **Save page**: a new HTML file that contains the states |
| use my states on another page | **Save to file** there, **Load from file** here |
| know the time and the memory of each state | **Measure**: every state is played and listed |
| repeat what I just did | **Replay**: the page does all steps again and compares the selected rows and the drawn numbers |
| report a problem | **Save log**, and send this file with the page |

The browser keeps your states for this page on this computer. The time of the last change and the memory of the data are always shown at
the right end of the bar with the control tabs.

## 3. Give states to the page in the code

`snapshots` can be a dictionary. A value is what the control shows; a control is called by its `name`, or by its column.

```python
snapshots = {
    "states": {"positive A": {"A": [0, "max"]},                                       # "min" and "max": the ends of the control
               "fine, no missing B": {"nBins": 50, "B": {"value": [-1, 1], "state": "−∅"}}},   # with the small button
    "default": "positive A",                                                          # the page opens in this state
    "queries": ["adf.draw('B:A', type='scatter')"],                                   # written into the saved file, for comparison
}
```

| Value of `snapshots` | Result |
|---|---|
| not given | no tab |
| `True` | the tab, only with the state **start** |
| `"my_states.json"` | the tab with the states of a file made by **Save to file** |
| a dictionary | `states` (as above, or the path of a file), `default`, `name` (of the page), `queries`, `tab` (`False`: open in the default state, without the tab) |

Two controls with the same name are refused; give them different names with `{"name": ...}`. The option `show_performance` (`True` or `False`) shows or
hides time and memory without the tab.

## 4. Compare two versions of a page

The monitor plays all states of a page, or a saved log, and writes time, memory and all drawn numbers into a file. `compare` says what became worse.

```bash
python3 -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.page_monitor measure old_page.html old.json
python3 -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.page_monitor measure new_page.html new.json
python3 -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.page_monitor compare old.json new.json
python3 -m RootInteractive.InteractiveDrawing.bokeh.headless.dashboards.page_monitor replay new_page.html log.json result.json
```

## 5. Good to know

- **Program text of a file** (for example a text query in a state or in a log) is shown first and runs only after you press **Use text**. Read it.
- **A text query with an error** selects nothing new: the page keeps the query before. Such a state is restored with the query of the code, and
  the page says so.
- **What does not fit** is named, for example a control that this page does not have. If a control does not take its value, the page goes back to
  the state before.
- **Replay** compares which rows are selected and all drawn numbers, for each figure and each axis. A step without numbers is "not checked". A log
  that was made before 2026-12-31 has to be recorded again.
- **Not compared by the replay:** the limits of the axes and of the color scale.
- **A single slider** (`"slider"`, one value) on a column that is calculated with a parameter keeps the rows around its value. If you move the slider
  first and the parameter after it, the restored state can select a few rows more or less: move the slider last.
