from bokeh.models import *
from RootInteractive.InteractiveDrawing.bokeh.bokehTools import *
from RootInteractive.InteractiveDrawing.bokeh.PageStates import PageStates, addSnapshotsTab, controlTabs, fillPageStates, pageOption
from RootInteractive.InteractiveDrawing.bokeh.PagePerformance import PagePerformance, showPerformance
from RootInteractive.InteractiveDrawing.bokeh.StyleTab import addStyleTab
from RootInteractive.InteractiveDrawing.bokeh.styleSettings import PAGE_FIT, StyleReport, joinStyles, readStyle
import logging


class bokehDrawSA(object):

    def __init__(self, source, query, varX, varY, varColor, widgetsDescription, p, **kwargs):
        """
        :param source:           input data frame
        :param query:            query string
        :param varX:             X variable name
        :param varY:             : separated list of the Y variables
        :param varColor:         color map variable name
        :param widgetsDescription:     :  separated string - list of widgets separated by ','
                                  slider:
                                    Requires 4 or 5 numbers as parameters
                                    for single valued sliders: slider.name(min,max,step,initial value)
                                      Ex: slider.commonF(0,15,5,0)
                                    for Ranged sliders: slider.name(min,max,step,initial start value, initial end value)
                                      Ex: slider.commonF(0,15,5,0,10)


        :param p:                template figure
        :param options:          optional drawing parameters
                                 - ncols - number fo columns in drawing
                                 - commonX=?,commonY=? - switch share axis
                                 - size
                                 - errX=?  - query for errors on X-axis
                                 - errY=?  - array of queries for errors on Y
                                 Tree options:
                                 - variables     - List of variables which will extract from ROOT File
                                 - nEntries      - number of entries which will extract from ROOT File
                                 - firstEntry    - Starting entry number
                                 - mask          - mask for variable names
                                 - verbosity     - first bit: verbosity for query for every update
                                                 - second bit: verbosity for source file.
        Example usage in:
            test_bokehDrawArray.py
        """

        # define default options
        options = {
            'nCols': 2,
            'tools': 'pan,box_zoom, wheel_zoom,box_select,lasso_select,reset',
            'tooltips': [],
            'tooltip':[],
            'y_axis_type': 'auto',
            'x_axis_type': 'auto',
            'plot_width': 400,
            'plot_height': 400,
            'bg_color': '#fafafa',
            'color': "navy",
            'line_color': "white",
            'widgetLayout':'',
            'nPointRender': 10000
        }
        options.update(kwargs)
        self.options=options
        self.widgetLayout=options['widgetLayout']
        self.isNotebook = get_ipython().__class__.__name__ == 'ZMQInteractiveShell'
        if isinstance(source, pd.DataFrame):
            if (self.verbosity >> 1) & 1:
                logging.info("Panda DataFrame is parsing...")
            df = source
        else:
            if (self.verbosity >> 1) & 1:
                logging.info('source is not a Panda DataFrame, assuming it is ROOT::TTree')
            treeoptions = {
                'nEntries': source.GetEntries(),
                'firstEntry': 0,
                'columnMask': 'default'
            }
            treeoptions.update(kwargs)

            variableList = constructVariables(query, varX, varY, varColor, widgetsDescription, self.verbosity, **kwargs)
            df = treeToPanda(source, variableList, query, nEntries=treeoptions['nEntries'], firstEntry=treeoptions['firstEntry'], columnMask=treeoptions['columnMask'])

        if query is None:
            self.dataSource = df.copy()
        else:
            self.dataSource = df.query(query).copy()
        if hasattr(df, 'metaData'):
            self.dataSource.metaData = df.metaData
        self.cdsOrig = None
        if len(varX) == 0:
            return
        self.figure, self.cdsSel, self.plotArray = (None, None, None)
        self.plotArray.append(self.initWidgets(widgetsDescription))
        self.pAll=gridplotRow(self.plotArray)
        self.handle=show(self.pAll,notebook_handle=self.isNotebook)
        self.cmapList = None
        self.histoList = None
        self.cdsHistoSummary = None
        self.profileList = None
        self.paramDict = None
        self.aliasDict = None
        self.plotDict = None

    @classmethod
    def fromArray(cls, dataFrame, query, figureArray, widgetsDescription, **kwargs):
        """
        * Constructor of  interactive standalone figure array
        * Example usage in test_bokehDrawArray.py
            * for list opf options see tutorials
               *  https://github.com/miranov25/RootInteractive/blob/master/RootInteractive/tutorial/bokehDraw/standAlone.ipynb
               *  https://github.com/miranov25/RootInteractive/blob/master/RootInteractive/tutorial/bokehDraw/test_bokehClientHistogram.ipynb
               *  https://github.com/miranov25/RootInteractive/blob/master/RootInteractive/tutorial/bokehDraw/customJsColumns.ipynb

        :param widgetsDescription:
        :param dataFrame:      input data frame currently it is panda plan intefrace others (vaex)
        :param query:          panda (later vaex) query to select subset of the data
        :param figureArray:    list of figure - [[varX ] [ varY], {figure options}]
        :param kwargs:         widgetArray, layout=figureLayout, tooltips=tooltips,widgetLayout=widgetLayout,sizing_mode

        example:
                >>> figureArray = [
                >>>    [['A'], ['histoA']],
                >>>    [['A'], ['histoAB'], {"visualization_type": "colZ", "show_histogram_error": True}],
                >>>    [['A'], ['histoAB']],
                >>>    [['B'], ['histoTransform'], {"flip_histogram_axes": True}],
                >>>    ["tableHisto", {"rowwise": False}]
                >>> ]
                >>> figureLayoutDesc=[
                >>>    [0, 1,  {'commonX': 1, 'y_visible': 1, 'x_visible':1, 'plot_height': 200}],
                >>>    [2, 3, {'y_visible': 1, 'x_visible':1, 'plot_height': 200}],
                >>>    [4, {'plot_height': 40}],
                >>>    {'plot_height': 100, 'sizing_mode': 'scale_width', 'y_visible' : 2, "size": 5}
                >>> ]
                >>> xxx = bokehDrawSA.fromArray(df, "A>0", figureArray, widgetParams, layout=figureLayoutDesc, tooltips=tooltips,
                >>>                        widgetLayout=widgetLayoutDesc, sizing_mode="scale_width", histogramArray=histoArray)

        The page option snapshots (PHASE_5_6_1): True adds the tab "Snapshots", where the state of all controls is saved under a
        name and restored; a path or a dictionary gives saved states to the page. See PageStates.py.
        The page option style (PHASE_5_7): the look, with dfdraw's names: {"profile.markersize": 8}, a file of dfdraw's save_style, or
        a ready style ("presentation"). A figure's own option style changes only the names it gives. All names:
        doc/RootInteractive_STYLE_SETTINGS.md.
        The page option style_controls=True, with page_layout="window": the control tab "Style", which changes the look on the page.
        With it comes the control tab "Statistics": mean or median, kind of the error bars, quantiles, minimum of entries,
        the statistics box in the plots.
        With it comes the control tab "Labels", which changes the texts: titles, plot headings, names of the legend; label_controls=False
        leaves it out.
        The page option show_performance: the time of the last change and the memory of the data at the right end of the bar with the
        tabs of the controls; not given: as snapshots. See PagePerformance.py.

        :return:
        """
        options={
            'nPointRender': 10000,
            "histogramArray": [],
            'parameterArray': [],
            "sourceArray": []
        }
        options.update(kwargs)
        snapshots = pageOption(options.pop("snapshots", None))
        withPerformance = showPerformance(options.pop("show_performance", None), snapshots)
        if options.get("style") is not None:                   # PHASE_5_7: a dictionary, a file of dfdraw or a ready style
            options["style"] = joinStyles(readStyle(options["style"]))
        options["style_report"] = styleReport = StyleReport()
        # PHASE_5_7: the page option style_controls: the control tab "Style"
        styleControls = options.get("style_controls")
        if styleControls not in (None, True, False):
            raise ValueError(f"style_controls must be True or False; got {styleControls!r}")
        if styleControls and options.get("page_layout") is None:
            raise ValueError("style_controls is used with page_layout='window': the page then gives the plots and texts their sizes")
        # the option label_controls: the control tab "Labels", which changes the texts; left out: with the tab "Style"
        labelControls = options.pop("label_controls", None)
        if labelControls not in (None, True, False):
            raise ValueError(f"label_controls must be True or False; got {labelControls!r}")
        if labelControls and not styleControls:
            raise ValueError("label_controls is used with style_controls=True")
        labelControls = bool(styleControls) and labelControls is not False
        options["style_figures"] = styleFigures = []
        options["page_controls"] = pageControls = []          # filled by the page builder: every control with its name
        kwargs=options
        tmp=""
        optionList=[]
        nFigures = 0
        for fig in figureArray:
            if isinstance(fig,dict):
                optionList.append(fig)
                continue
            nFigures = nFigures + 1
            if fig[0] == 'table':    continue
            for entry in fig:
                if isinstance(entry, dict):
                    optionList.append(entry)
                    continue
                for word in entry:
                    if isinstance(word, tuple):
                        tmp += ",".join(word)+":"
                    else:
                        tmp+=word+":"
        varList=""
        for word in re.split('[^a-zA-Z0-9]', tmp[:-1]):
            if not word.isnumeric():
                varList += word + ":"
        if type(widgetsDescription)==str:
            varList += widgetsDescription
        kwargs["optionList"]=optionList
        self = cls(dataFrame, query, "", "", "", "", None, variables=varList, **kwargs)
        if "arrayCompression" in options:
            self.isNotebook = False
        mergedFigureArray = figureArray + widgetsDescription
        enhancedAliasArray = [{"name":"index","variables":[],"v_func":"""
            const arange = Array(data_source.get_length());
            for (let i=0; i<arange.length; i++) arange[i] = i;
            return arange;
        """}] + options.get("aliasArray", [])
        options["aliasArray"] = enhancedAliasArray
        self.figure, self.cdsSel, self.plotArray, self.cmapList, self.cdsOrig, self.histoList,\
            self.cdsHistoSummary, self.profileList, self.paramDict, self.aliasDict, self.plotDict = bokehDrawArray(self.dataSource, None, mergedFigureArray, **options)
        # self.cdsOrig=ColumnDataSource(dataFrameOrig)
        #self.Widgets = self.initWidgets(widgetString)
        if isinstance(self.widgetLayout, list) or isinstance(self.widgetLayout, dict):
            widgetList=processBokehLayoutArray(self.widgetLayout, self.plotArray[nFigures:], self.plotDict)
            widgetList = _withLegendLine(widgetList, [v for k, v in self.plotDict.items() if k.startswith("ri_table_line:")])
        pageStates = PageStates()
        performance = PagePerformance(page_states=pageStates)
        if styleControls:
            figureTabs = self.figure if isinstance(self.figure, Tabs) else None
            widgetList = addStyleTab(widgetList, styleFigures, figureTabs, pageControls, [t.child for t in figureTabs.tabs] if figureTabs else None,
                                     labelControls)
        if snapshots is not None and snapshots.get("tab", True):
            widgetList = addSnapshotsTab(widgetList, pageStates, performance)
        if withPerformance:
            widgetList = controlTabs(widgetList)
            widgetList.performance = performance
        page_fit = pageFit(options)
        styleReport.page = joinStyles(options.get("style"), *(readStyle(f["style"]) for f in figureArray if isinstance(f, dict) and
                                                              f.get("style") is not None))
        if page_fit is not None:
            styleReport.used |= set(PAGE_FIT)
        styleReport.tell()                          # the names that were changed and do nothing here, in one line
        if page_fit is not None:                    # PHASE_5_6 group C: figures and controls on one screen
            self.pAll = fitPage(self.figure, widgetList, page_fit)
        else:
            self.pAll=gridplotRow([self.figure, widgetList], sizing_mode=self.options.get('sizing_mode', 'scale_width'))
        # PHASE_5_6_1: on every page, so that the tests and a monitor restore a state as the user does
        self.pAll.tags = list(self.pAll.tags) + [pageStates, performance]
        fillPageStates(pageStates, snapshots, pageControls, self.pAll, self.paramDict, options.get("parameterArray"),
                       self.dataSource, options.get("sourceArray"))
        self.pageStates = pageStates
        self.widgetList=widgetList
        #self.pAll=column([self.figure,widgetList],sizing_mode=self.options['sizing_mode'])
        self.handle=show(self.pAll,notebook_handle=self.isNotebook)
        return self

    def initWidgets(self, widgetsDescription):
        """
        Initialize widgets

        :param widgetsDescription:
            example
                >>>  widgetParams=[['range', ['A']], ['slider', ['AA'], {'bins': 10}],  ['select',["Bool"]]]
        :return: VBox includes all widgets
        """
        if type(widgetsDescription)==list:
            widgetList= makeBokehWidgets(self.dataSource, widgetsDescription, self.cdsOrig, self.cdsSel, self.histoList,
                                         self.cmapList, self.cdsHistoSummary, self.profileList, self.paramDict, self.aliasDict, nPointRender = self.options['nPointRender'])
            if isinstance(self.widgetLayout, list) or isinstance(self.widgetLayout, dict):
                widgetList=processBokehLayoutArray(self.widgetLayout, widgetList)
            else:
                widgetList=column(widgetList)
            return widgetList
        raise RuntimeError("String based interface for widgets no longer supported")

    verbosity = 0

def constructVariables(query, varX, varY, varColor, widgetString, verbosity, **kwargs):
    varList = []
    optionParse=["variables","errY","errX","size","markers","colorZvar"]
    varSource = [varColor, varX, varY, widgetString, query]
    for option in optionParse:
            if option in kwargs.keys():
                 varSource.append(kwargs[option])
    if 'tooltips' in kwargs.keys():
        for tip in kwargs["tooltips"]:
            varSource.append(tip[1].replace("@", ""))

    for figOption in  kwargs['optionList']:
        for option in optionParse:
            if option in figOption.keys():
                varSource.append(figOption[option])
    toRemove = [r"^tab.*", r"^query.*", r"^accordion.*", "^False", "^True", "^false", "^true"]
    toReplace = ["^slider.", "^checkbox.", "^dropdown.","^multiselect."]
    varList += getAndTestVariableList(varSource, toRemove, toReplace, verbosity)
    if 'tooltip' in kwargs.keys():
        tool = str([str(a[1]) for a in kwargs["tooltip"]])
        varList += filter(None, re.split('[^a-zA-Z0-9_]', tool))
    variableList = ""
    for var in set(varList):
        if len(variableList) > 0: variableList += ":"
        variableList += var
    return variableList


def _withLegendLine(widgetList, tableLines=()):
    """PHASE_5_4 6.3: one short legend line in every tab of controls, when the page has a range control's popup.
    Stage 3 (8.3): the table lines ("main: 789 400 / 1 000 000 selected") at the start of the first legend line."""
    from bokeh.layouts import column, row
    from bokeh.models import Div, InlineStyleSheet, TabPanel
    from RootInteractive.InteractiveDrawing.bokeh.PopupButton import PopupButton
    from RootInteractive.InteractiveDrawing.bokeh.bokehTools import LEGEND_TEXT
    if widgetList is None or not list(widgetList.select({"type": PopupButton})):
        return widgetList

    pending = list(tableLines)

    def legend(lines):
        div = Div(text=LEGEND_TEXT, name="ri_legend", sizing_mode="stretch_width", margin=(2, 5, 0, 5),
                  stylesheets=[InlineStyleSheet(css=":host{line-height:16px;font-size:12px}")])
        if not lines:
            return div
        return row(list(lines) + [div], sizing_mode="stretch_width")

    def popups_of(line):
        """PHASE_5_4 iteration 2b (stage 3 item 3): the popups of the controls of the line's own table, from the
        statistics model the line carries (its tags)."""
        st = next((t for t in line.tags if type(t).__name__ == "RIStatistics"), None)
        if st is None or line.id not in st.table_lines:
            return set()
        t = st.table_lines.index(line.id)
        return {st.popups[k] for k in range(len(st.control_tables)) if st.control_tables[k] == t and st.popups[k]}

    def another_view(line, k):
        """PHASE_5_4 iteration 2c (2C-12): one more view of a table line, for another tab with controls of its table;
        the statistics model writes the same text into it."""
        from RootInteractive.InteractiveDrawing.bokeh.bokehTools import _tableLine
        st = next((t for t in line.tags if type(t).__name__ == "RIStatistics"), None)
        view = _tableLine(line.name[len("ri_table_line:"):])
        view.name = f"{line.name}#{k}"
        view.tags = list(view.tags) + ([st] if st is not None else [])
        if st is not None and line.id in st.table_lines:
            st.extra_lines = list(st.extra_lines) + [view.id]
            st.extra_line_tables = list(st.extra_line_tables) + [st.table_lines.index(line.id)]
        return view

    panels = [m for m in widgetList.select({"type": TabPanel})]
    if panels:
        withPopups = [p for p in panels if list(p.child.select({"type": PopupButton}))]
        # each table line goes to the tabs that hold a control of its own table: the line itself to the first, a view
        # of it to every other (iteration 2c, 2C-12; before, only the first showed it); a line whose controls are in no
        # tab (laid out elsewhere) goes to the first tab with controls, as before
        own = {id(p): [] for p in withPopups}
        for line in pending:
            ids = popups_of(line)
            targets = [p for p in withPopups if any(b.id in ids for b in p.child.select({"type": PopupButton}))]
            if not targets and withPopups:
                targets = [withPopups[0]]
            for k, target in enumerate(targets):
                own[id(target)].append(line if k == 0 else another_view(line, k))
        pending.clear()
        for panel in withPopups:
            panel.child = column([legend(own[id(panel)]), panel.child], sizing_mode="stretch_width")
        return widgetList
    lines = list(pending)
    pending.clear()
    return column([legend(lines), widgetList], sizing_mode="stretch_width")
