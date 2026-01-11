# from pathlib import Path
# print(Path.cwd())

# Console Run - pwd
# Console Run - ls

# streamlit run app.py

import numpy as np
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Vector Geometry", layout="wide")

# -------------------------
# Helpers
# -------------------------
EPS = 1e-12

def norm(v: np.ndarray) -> float:
    return float(np.sqrt(np.dot(v, v)))

def unit(v: np.ndarray) -> np.ndarray:
    n = norm(v)
    return v / n if n > EPS else np.zeros_like(v)

def clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))

def arrow(fig, x0, y0, x1, y1, name, width=5, dash=None, hovertext=None):
    """
    Draw a vector from (x0,y0) to (x1,y1).
    - Uses a clean line + endpoint marker
    - Adds a small arrowhead annotation
    - Hover shows a compact details panel
    """
    fig.add_trace(
        go.Scatter(
            x=[x0, x1],
            y=[y0, y1],
            mode="lines+markers",
            name=name,
            line=dict(width=width, dash=dash),
            marker=dict(size=8),
            hovertemplate=(hovertext or f"{name}<br>({x1:.2f},{y1:.2f})") + "<extra></extra>",
        )
    )
    fig.add_annotation(
        x=x1, y=y1, ax=x0, ay=y0,
        xref="x", yref="y", axref="x", ayref="y",
        showarrow=True, arrowhead=3, arrowsize=1.15, arrowwidth=max(1, width - 2),
        opacity=0.9
    )

def explain_block(title: str, body: str):
    st.markdown(f"### {title}\n{body}")

# -------------------------
# Page Intro
# -------------------------
st.title("Vector Geometry Playground (x, y)")
st.caption("Simple, pretty plot. Hover the arrows to see details.")

# -------------------------
# Top guide toggle
# -------------------------
show_guide = st.toggle("📌 Show guide", value=True)
if show_guide:
    st.info(
        """
**What to do**
1) Move **a_x, a_y** to set vector **a = (a_x, a_y)**.  
2) Define **b** either manually or with the alignment slider.  
3) Hover **a** or **b** on the plot to see their coordinates, length, and angle info.

**What to look for**
- If alignment → **0**, vectors become perpendicular (dot ≈ 0).
- If alignment → **+1**, they point the same way.
- If alignment → **−1**, they point opposite ways.
        """
    )

st.markdown("---")

# -------------------------
# Sidebar (controls)
# -------------------------
st.sidebar.header("Vector a")
ax = st.sidebar.slider("a_x (coordinate 1)", -5.0, 5.0, 3.0, 0.1)
ay = st.sidebar.slider("a_y (coordinate 2)", -5.0, 5.0, 2.0, 0.1)

st.sidebar.header("Vector b")
b_mode = st.sidebar.radio(
    "Define b using:",
    ["Manual (b_x, b_y)", "Alignment slider (cos θ)"],
    index=1,
)

if b_mode == "Manual (b_x, b_y)":
    bx = st.sidebar.slider("b_x (coordinate 1)", -5.0, 5.0, 1.0, 0.1)
    by = st.sidebar.slider("b_y (coordinate 2)", -5.0, 5.0, 3.0, 0.1)
    b = np.array([bx, by], dtype=float)
else:
    st.sidebar.write(
        "- **+1** same direction\n"
        "- **0** perpendicular\n"
        "- **−1** opposite direction"
    )
    corr = st.sidebar.slider("alignment (cos θ)", -1.0, 1.0, 0.0, 0.01)
    b_len = st.sidebar.slider("||b|| (length)", 0.0, 6.0, 3.0, 0.1)

    a_tmp = np.array([ax, ay], dtype=float)
    a_u = unit(a_tmp)
    if norm(a_tmp) < EPS:
        a_u = np.array([1.0, 0.0])

    perp = np.array([-a_u[1], a_u[0]], dtype=float)
    perp_weight = float(np.sqrt(max(0.0, 1.0 - corr**2)))
    b_dir = corr * a_u + perp_weight * perp
    b = b_len * unit(b_dir)

# Optional extras (nothing added unless checked)
st.sidebar.header("Optional overlays")
show_add = st.sidebar.checkbox("Show a + b", False)
show_proj = st.sidebar.checkbox("Show proj_b(a) + residual", False)
show_unit = st.sidebar.checkbox("Show unit vectors (direction only)", False)
show_b_line = st.sidebar.checkbox("Show full b-direction line", False)

st.sidebar.header("Plot")
lim = st.sidebar.slider("Zoom (axis limit)", 3, 12, 6, 1)
show_grid = st.sidebar.checkbox("Show grid", True)

# -------------------------
# Core math
# -------------------------
a = np.array([ax, ay], dtype=float)

na, nb = norm(a), norm(b)
dot = float(np.dot(a, b))

if na > EPS and nb > EPS:
    cos_th = dot / (na * nb)
    cos_th = clamp(cos_th)
    theta = float(np.degrees(np.arccos(cos_th)))
else:
    cos_th = np.nan
    theta = np.nan

# Projection of a onto b (only used if enabled)
if nb > EPS:
    proj = (dot / float(np.dot(b, b))) * b
else:
    proj = np.array([0.0, 0.0])
resid = a - proj

au = unit(a)
bu = unit(b)

# -------------------------
# Layout
# -------------------------
col_plot, col_text = st.columns([2, 1], gap="large")

with col_text:
    st.subheader("Numbers (simple)")

    st.markdown(
        f"""
**a (coordinate 1, coordinate 2)** = **({a[0]:.2f}, {a[1]:.2f})**  
**b (coordinate 1, coordinate 2)** = **({b[0]:.2f}, {b[1]:.2f})**
"""
    )

    explain_block(
        "Length",
        f"""
- **||a|| = {na:.3f}**
- **||b|| = {nb:.3f}**

Length answers: “how long is the arrow?”
""",
    )

    explain_block(
        "Dot product (alignment)",
        f"""
- **a · b = {dot:.3f}**

Interpretation:
- positive → same-ish direction
- ~0 → perpendicular
- negative → opposite-ish direction
""",
    )

    if np.isfinite(theta):
        explain_block(
            "Angle",
            f"""
- **cos(θ) = {cos_th:.3f}**
- **θ = {theta:.1f}°**
""",
        )
    else:
        st.info("Angle is undefined if one vector is near zero.")

    if abs(dot) < 1e-9 and na > 1e-9 and nb > 1e-9:
        st.success("Currently: a · b ≈ 0 → vectors are perpendicular.")

# -------------------------
# Plot (simple but pretty)
# -------------------------
with col_plot:
    st.subheader("Plot (hover vectors for details)")
    fig = go.Figure()
    fig.update_layout(template="plotly_white")

    # axes
    fig.add_shape(type="line", x0=-lim, y0=0, x1=lim, y1=0, line=dict(width=2))
    fig.add_shape(type="line", x0=0, y0=-lim, x1=0, y1=lim, line=dict(width=2))

    # Only show raw vs unit if checked
    A = au if show_unit else a
    B = bu if show_unit else b

    # Hover details (compact, useful)
    a_hover = (
        f"<b>a</b><br>"
        f"coord1 = {A[0]:.2f}<br>"
        f"coord2 = {A[1]:.2f}<br>"
        f"||a|| = {norm(A):.2f}"
    )
    if np.isfinite(theta):
        a_hover += f"<br>angle to b = {theta:.1f}°"

    b_hover = (
        f"<b>b</b><br>"
        f"coord1 = {B[0]:.2f}<br>"
        f"coord2 = {B[1]:.2f}<br>"
        f"||b|| = {norm(B):.2f}"
    )
    if np.isfinite(theta):
        b_hover += f"<br>angle to a = {theta:.1f}°"

    # Draw only a and b by default
    arrow(fig, 0, 0, A[0], A[1], "a", width=6, hovertext=a_hover)
    arrow(fig, 0, 0, B[0], B[1], "b", width=6, hovertext=b_hover)

    # Optional overlays (ONLY if checked)
    if show_add:
        S = A + B
        s_hover = f"<b>a + b</b><br>coord1 = {S[0]:.2f}<br>coord2 = {S[1]:.2f}<br>||a+b|| = {norm(S):.2f}"
        arrow(fig, 0, 0, S[0], S[1], "a + b", width=4, hovertext=s_hover)

    if show_b_line and norm(B) > EPS:
        bu2 = unit(B)
        fig.add_shape(
            type="line",
            x0=-lim * bu2[0], y0=-lim * bu2[1],
            x1= lim * bu2[0], y1= lim * bu2[1],
            line=dict(width=1, dash="dot"),
        )

    if show_proj and (not show_unit):
        p_hover = f"<b>proj_b(a)</b><br>coord1 = {proj[0]:.2f}<br>coord2 = {proj[1]:.2f}<br>||proj|| = {norm(proj):.2f}"
        arrow(fig, 0, 0, proj[0], proj[1], "proj_b(a)", width=6, hovertext=p_hover)

        r_hover = f"<b>residual</b><br>coord1 = {resid[0]:.2f}<br>coord2 = {resid[1]:.2f}<br>||resid|| = {norm(resid):.2f}"
        arrow(fig, proj[0], proj[1], a[0], a[1], "residual", width=3, dash="dash", hovertext=r_hover)

    fig.update_layout(
        height=680,
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="closest",
    )

    fig.update_xaxes(
        range=[-lim, lim],
        zeroline=False,
        title="Coordinate 1 (x)",
        showgrid=show_grid,
        showline=True,
        mirror=True,
        ticks="outside",
    )
    fig.update_yaxes(
        range=[-lim, lim],
        zeroline=False,
        title="Coordinate 2 (y)",
        showgrid=show_grid,
        showline=True,
        mirror=True,
        ticks="outside",
        scaleanchor="x",
        scaleratio=1,
    )

    st.plotly_chart(fig, use_container_width=True)

# -------------------------
# Bottom explainer (keep, but short)
# -------------------------
st.markdown("---")
st.subheader("Key meanings (short)")

st.markdown(
    """
- **Length ||a||**: how big the vector is (overall magnitude).  
- **Dot product a · b**: alignment (same direction vs perpendicular vs opposite).  
- **Projection proj_b(a)** (optional): the part of **a** that lies along **b**.  
- **Residual a − proj_b(a)** (optional): what’s left (sideways to b).
    """
)
