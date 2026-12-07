"""Editable PowerPoint rendition of Figure 1, including its embedded XY data."""
from itertools import groupby
from math import ceil, floor
from pptx import Presentation
from pptx.chart.data import XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.util import Pt


def export_pptx(data, out):
    deck = Presentation()
    deck.slide_width, deck.slide_height = Pt(960), Pt(560)
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    rows, protocol = data["rows"], data["protocol"]
    total, slots = protocol["rounds"], protocol["slots"]
    split = total // 2
    low = floor(min(data["opt"])/10)*10-10
    high = ceil(max([*data["opt"], *[d["J"] for d in rows if d["J"] is not None]])/10)*10+10
    failed = sum(d["J"] is None for d in rows)
    series_data, styles = XyChartData(), []

    def add(name, points, color, marker=XL_MARKER_STYLE.NONE, size=4, width=0, dashed=False):
        series = series_data.add_series(name)
        for x,y in points:
            series.add_data_point(x, y)
        styles.append((color,marker,size,width,dashed))

    for i,(light,dark) in enumerate([("93BBC8","246680"),("E3AA8E","A35437")]):
        epoch = range(i*split+1,(i+1)*split+1)
        group = [d for d in rows if d["r"] in epoch]
        phase = group[0]["phase"]
        for valid in (True,False):
            points = [(d["r"]+.64*((d["slot"]+.5)/slots-.5), d["J"] if valid else low)
                      for d in group if (d["J"] is not None)==valid]
            if points:
                add(phase+(" proposals" if valid else " failed slots"),points,light,
                    XL_MARKER_STYLE.CIRCLE if valid else XL_MARKER_STYLE.X,3)
        minima = [(r,min((d["J"] for d in group if d["r"]==r and d["J"] is not None),default=None))
                  for r in epoch]
        for ok,segment in groupby(minima,key=lambda pair:pair[1] is not None):
            if ok:
                add(phase+" round minimum",segment,dark,XL_MARKER_STYLE.CIRCLE,4,1.5)
        opt=data["opt"][i]
        add(f"{phase} OPT {opt}",[(epoch.start-.45,opt),(epoch.stop-.55,opt)],dark,width=1.2,dashed=True)
    add("Intervention",[(split+.5,low),(split+.5,high)],"727E86",width=1,dashed=True)
    chart = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES,Pt(36),Pt(141),
                                   Pt(895),Pt(335),series_data).chart
    chart.has_title = chart.has_legend = False
    for series,(color,marker,size,width,dashed) in zip(chart.series,styles):
        series.smooth=False
        rgb=RGBColor.from_string(color)
        if width:
            series.format.line.color.rgb=rgb
            series.format.line.width=Pt(width)
            if dashed:
                series.format.line.dash_style=MSO_LINE_DASH_STYLE.DASH
        else:
            series.format.line.fill.background()
        series.marker.style=marker
        if marker!=XL_MARKER_STYLE.NONE:
            series.marker.size=size
            series.marker.format.fill.solid()
            series.marker.format.fill.fore_color.rgb=rgb
            series.marker.format.line.color.rgb=rgb
    for axis,lower,upper in [(chart.category_axis,.5,total+.5),(chart.value_axis,low,high)]:
        axis.minimum_scale,axis.maximum_scale=lower,upper
        axis.tick_labels.font.size=Pt(12)
    # Integer ticks. The chart domain is half-integer so use label-free plot sides.
    chart.category_axis.minimum_scale=0
    chart.category_axis.maximum_scale=total+1
    chart.category_axis.major_unit=max(1,total//8)
    chart.value_axis.has_major_gridlines=True
    chart.value_axis.major_gridlines.format.line.color.rgb=RGBColor.from_string("E0E7E9")

    def text(name,value,x,y,w,h,size,*,bold=False,color="213847",fill=None):
        shape=slide.shapes.add_textbox(Pt(x),Pt(y),Pt(w),Pt(h))
        shape.name=name
        if fill:
            shape.fill.solid()
            shape.fill.fore_color.rgb=RGBColor.from_string(fill)
        frame=shape.text_frame
        frame.word_wrap=True
        frame.margin_top=frame.margin_bottom=Pt(1)
        frame.margin_left=frame.margin_right=Pt(4)
        para=frame.paragraphs[0]
        para.text=value
        para.font.name="Aptos"
        para.font.size=Pt(size)
        para.font.bold=bold
        para.font.color.rgb=RGBColor.from_string(color)

    text("Figure title","Proposal makespans across an order and routing change",25,12,920,36,26,bold=True)
    mode="Scripted-policy pilot" if protocol["no_model"] else "RSS model run"
    text("Budget",f"{mode}   |   {total} rounds, {slots} proposals per round   |   seed {protocol['seed']}",25,57,460,31,14)
    text("Nominal optimum",f"Nominal order book   /   OPT {data['opt'][0]}",25,92,450,21,14,color="246680",bold=True)
    text("Updated optimum",f"+2 valves, fine boring rerouted   /   OPT {data['opt'][1]}",25,115,470,23,14,color="A35437",bold=True)
    claim=data["event"]["claim"]
    short_claim=claim if len(claim)<=58 else claim[:57]+"…"
    text("Post-event prompt",f"Round {split+1} · Logged prompt excerpt\n{data['event']['excerpt']}\nSelected intention: {short_claim}",
         523,51,394,84,13,fill="FFF4D9")
    connector=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Pt(526),Pt(135),Pt(505),Pt(148))
    connector.line.color.rgb=RGBColor.from_string("727E86")
    text("Y axis","Makespan (time units)",26,139,240,20,13,bold=True)
    text("X axis","RSS optimization round",395,473,270,26,16,bold=True)
    text("Legend",f"Dot: one verified proposal     Solid: minimum within round     Dashed: certified OPT     Failed: {failed}/{len(rows)}"+
         (" (crosses at axis floor)" if failed else ""),42,509,895,36,14)
    slide.notes_slide.notes_text_frame.text=data["event"]["excerpt"]+"\nSelected intention: "+claim
    deck.save(out/"figure1.pptx")
