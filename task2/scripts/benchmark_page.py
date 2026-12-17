"""Standalone Task 2 comparison view. Use the same map scale across all runs."""

import math
from html import escape

NAMES = {"doors": "Joint A*", "reservation": "Reservation-based", "parking": "Parking-and-Wait",
         "doors_cbs": "CBS + time-expanded A*"}
COLOURS = {"A": "#1465ba", "B": "#c25020"}
CSS = """
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#162e43;font:15px/1.45 system-ui,sans-serif}
main{max-width:1240px;margin:auto;padding:30px 3%}header,.line{display:flex;align-items:center;gap:12px;justify-content:space-between;flex-wrap:wrap}
header{border-bottom:2px solid #164560;padding-bottom:18px}h1,h2,p{margin:0}h1{font-size:clamp(22px,3vw,32px);letter-spacing:-.04em;overflow-wrap:anywhere}
h2{font-size:19px;letter-spacing:-.02em}section{margin:24px 0}small,p,li{color:#506276;font-size:13px}p{margin:5px 0}
.kicker{font-weight:700;letter-spacing:.12em;text-transform:uppercase;font-size:12px;color:#0c6967}
.wrap,figure{background:white;border:1px solid #d4dfe9;border-radius:10px;overflow:auto;margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
th,td{padding:11px 10px;border-bottom:1px solid #e6ebf1}th{background:#e8eef4;color:#384c60;font-size:12px}
th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:#e8eef4}
th[scope=colgroup]{text-align:center;padding:6px;border-bottom:2px solid currentColor}
.poses :is(td,th):nth-child(3),.poses :is(td,th):nth-child(8){border-left:1px solid #d4dfe9}
td:first-child{background:white}tbody tr:last-child td{border:0}td small,figcaption small{display:block;font-size:11px;max-width:180px;overflow-wrap:anywhere;white-space:normal}
.tag{display:inline-block;border-radius:5px;padding:3px 7px;background:#fff1d8;color:#844410;font-size:12px;font-weight:700}
.ok{background:#dbf4e9;color:#0a624a}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,245px),1fr));gap:14px}
figure{padding:12px;margin:10px 0 0}figcaption{font-weight:650}figcaption small{font-weight:400;max-width:100%}
svg{display:block;width:100%;margin-top:8px;background:#f7f9fc}li{overflow-wrap:anywhere;margin:5px 0}
@media print{body{background:white}main{padding:0}th,td{font-size:9px;padding:5px}.wrap,figure{break-inside:avoid;overflow:visible}
.cards{grid-template-columns:repeat(2,minmax(0,1fr))}section{margin:12px 0}h1{font-size:22px}p,small{font-size:11px}}
"""


def text(value):
    return escape(str(value)) if value is not None else "—"


def num(value, digits=3, scale=1):
    return f"{value * scale:.{digits}f}" if value is not None and math.isfinite(value) else "—"


def tag(label, good):
    return f'<span class="tag {"ok" if good else ""}">{text(label)}</span>'


def table(headings, data, grouped=False):
    top = ""
    if grouped:
        top = '<tr><th colspan="2"></th>' + "".join(
            f'<th colspan="5" scope="colgroup" style="color:{colour}">Robot {k}</th>'
            for k, colour in COLOURS.items()) + "</tr>"
    head = "".join(f'<th scope="col">{h}</th>' for h in headings)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>" for cells in data)
    return f'<div class="wrap"><table><thead>{top}<tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def plots(rows, labels, offline):
    traces = [r.get("trace") or {} for r in rows]
    points = [p for trace in traces for key in COLOURS for p in trace.get(key, [])]
    if not points:
        return ""
    x, y = zip(*(p[:2] for p in points))
    scale = min(264 / max(.1, max(x) - min(x)), 164 / max(.1, max(y) - min(y)))
    cx, cy = (min(x) + max(x)) / 2, (min(y) + max(y)) / 2

    def xy(p):
        return f"{155 + scale * (p[0] - cx):.2f},{100 - scale * (p[1] - cy):.2f}"

    step = 10 ** math.floor(math.log10(90 / scale))
    step *= max(f for f in (1, 2, 5) if f * step * scale <= 90.001)
    grid = (f'<path d="M10 180v6h{step * scale:.2f}v-6" fill="none" stroke="#657a90"/>'
            f'<text x="10" y="176" font-size="10" fill="#42556c">{step:g} m</text>')
    cards = []
    for trace, label in zip(traces, labels):
        lines, marks = [], []
        for key, colour in COLOURS.items():
            path = trace.get(key)
            if not path:
                continue
            coords = " ".join(map(xy, path))
            dash = 'stroke-dasharray="6,3"' if key == "B" else ""
            lines.append(f'<polyline points="{coords}" stroke="{colour}" stroke-width="2.6" '
                         f'fill="none" stroke-linejoin="round" {dash}/>')
            for point, radius, fill in ((path[0], 3.5, colour), (path[-1], 7, "none")):
                a, b = xy(point).split(",")
                marks.append(f'<circle cx="{a}" cy="{b}" r="{radius}" fill="{fill}" stroke="{colour}" stroke-width="2"/>')
        plot = (f'<svg viewBox="0 0 310 200" role="img" aria-label="Paths of robots A and B">{grid}'
                + "".join(lines + marks) + "</svg>") if lines else "<p>No trace recorded.</p>"
        cards.append(f"<figure><figcaption>{label}</figcaption>{plot}</figure>")
    heading = "Planned paths" if offline else "Recorded paths"
    return (f'<section><div class="line"><h2>{heading}</h2><small>'
            f'<b style="color:{COLOURS["A"]}">A · solid</b> &nbsp; <b style="color:{COLOURS["B"]}">B · dashed</b>'
            ' &nbsp; ● Start &nbsp; ◯ Last point</small></div><div class="cards">' + "".join(cards)
            + '</div><p>All paths use the same map scale. Intersections can occur at different times.</p></section>')


def render(rows, title, mode, tolerance_m, tolerance_deg, matched):
    """Render every attempt, including excluded and incomplete runs."""
    offline = mode == "offline"
    source = {"simulation": "Gazebo ground truth", "physical": "Estimated physical poses",
              "offline": "Specified map poses"}[mode]
    labels = [f'<b>{text(NAMES.get(r.get("algorithm"), r.get("algorithm")))}</b><small>{text(r.get("run_id"))}</small>'
              for r in rows]
    eligible = {r.get("algorithm") for r in rows if r.get("eligible")}
    missing = [label for key, label in NAMES.items() if key not in eligible]
    pending = "" if matched else "<p>Still needed for a matched comparison — " + ", ".join(missing) + "</p>"
    status = "Four-way comparison ready" if matched else f"{len(eligible)} of 4 planners matched"
    blurb = ("A pass means a validated plan. Planned distance sums both robots’ routes. No robots moved." if offline else
             "Travel sums both paths. Separation is the smallest sampled centre distance. Goal error is the larger final error.")
    intro = (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
             f'<title>{text(title)} · Task 2</title><style>{CSS}</style><main><header><div>'
             f'<div class="kicker">Task 2 &nbsp; / &nbsp; MAPF &nbsp; / &nbsp; {text(mode)}</div>'
             f'<h1>Position swap · {text(title)}</h1></div>{tag(status, matched)}</header>')
    fields = [("planning_s", "Planning (s)"), ("phases", "Phases"), ("planned_m", "Planned (m)")]
    if not offline:
        fields += [("duration_s", "Duration (s)"), ("travelled_m", "Travel (m)"),
                   ("min_separation_m", "Min. sep. (m)"), ("max_goal_error_m", "Goal error (m)")]
    metrics, poses, notes = [], [], []
    for r, label in zip(rows, labels):
        outcome, check = r.get("outcome"), r.get("check")
        metrics.append([label, tag(outcome, outcome == "PASS"), "Yes" if r.get("eligible") else "No"]
                       + [num(r.get(key), 0 if key == "phases" else 3) for key, _ in fields])
        pose = [label, tag(check, check in ("MATCH", "REFERENCE"))]
        for k in "ab":
            pose += [f'{num(r.get(k+"_x_m"))}, {num(r.get(k+"_y_m"))}', num(r.get(k+"_yaw_deg"), 1),
                     num(r.get(k+"_shift_m"), 2, 100), num(r.get(k+"_turn_deg"), 2),
                     num(r.get(k+"_goal_shift_m"), 2, 100)]
        poses.append(pose)
        if r.get("note"):
            notes.append(f'<li><b>{text(r.get("run_id"))}</b> · {text(r["note"])}</li>')
    results = table(["Planner / run", "Outcome", "Eligible"] + [name for _, name in fields], metrics)
    headings = ["x, y (m)", "Yaw (°)", "Shift (cm)", "Turn (°)", "Goal Δ (cm)"]
    starts = table(["Planner / run", "Check"] + headings * 2, poses, grouped=True)
    issues = "<h2>Run notes</h2><ul>" + "".join(notes) + "</ul>" if notes else ""
    return (intro + pending + f'<section><h2>Run results</h2><p>{blurb} Use only eligible rows for performance comparisons.</p>'
            + results + '</section><section class="poses"><h2>Starting poses and goal shifts</h2>'
            + f'<p>{source}. Shifts are relative to the first complete pass. Turn measures the change in starting heading. Tolerances per robot are '
            + f'{100*tolerance_m:g} cm and {tolerance_deg:g}°. A dash means no data.</p>' + starts + "</section>"
            + issues + plots(rows, labels, offline)
            + '<p>These results compare the planners with their configured movement policies. Joint A* and CBS allow independent progress. '
            + 'Reservation and Parking-and-Wait synchronise at each phase boundary.</p></main></html>')
