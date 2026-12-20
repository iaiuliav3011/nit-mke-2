import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def _cable_profile(coords0, disp, elements, df_elements, cable_id):
    sub_els = [(idx, i, j) for idx, (i, j, cid) in enumerate(elements) if cid == cable_id]
    s_nodes = [0.0]
    dx_nodes = [float(disp[sub_els[0][1], 0])]
    dz_nodes = [float(disp[sub_els[0][1], 2])]
    s_bars, n_bars = [], []

    for idx, i, j in sub_els:
        L0 = float(np.linalg.norm(coords0[j] - coords0[i]))
        s_start = s_nodes[-1]
        s_end = s_start + L0
        s_nodes.append(s_end)
        dx_nodes.append(float(disp[j, 0]))
        dz_nodes.append(float(disp[j, 2]))

        N_val = float(df_elements.loc[idx, "Усилие N (кН)"])
        s_bars.extend([s_start, s_end, None])
        n_bars.extend([N_val, N_val, None])

    return s_nodes, dx_nodes, dz_nodes, s_bars, n_bars

def _build_lines(pts, elements, target_cid=None):
    xs, ys, zs = [], [], []
    for i, j, cid in elements:
        if target_cid is None or cid == target_cid:
            xs.extend([pts[i, 0], pts[j, 0], None])
            ys.extend([pts[i, 1], pts[j, 1], None])
            zs.extend([pts[i, 2], pts[j, 2], None])
    return xs, ys, zs

def render_results(coords0, elements, edited_nodes, disp, df_elements, reactions, logs):
    for msg in logs:
        st.warning(msg) if "⚠️" in msg else st.success(msg)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Макс. прогиб ΔZ (м)", f"{np.min(disp[:, 2]):.4f}")
    m2.metric("Макс. перемещение ΔX (м)", f"{np.max(np.abs(disp[:, 0])):.4f}")
    m3.metric("Макс. перемещение ΔY (м)", f"{np.max(np.abs(disp[:, 1])):.4f}")
    m4.metric("Макс. усилие N (кН)", f"{df_elements['Усилие N (кН)'].max():.3f}" if not df_elements.empty else "0.0")

    st.subheader("3D-модель системы нитей")
    vis_col1, vis_col2 = st.columns([1, 3])
    scale = vis_col1.slider("Масштаб отображения прогибов", 1.0, 50.0, 1.0, 0.5)
    show_nums = vis_col2.checkbox("Показывать номера узлов на 3D-схеме", value=False)

    coords_vis = coords0 + disp * scale
    fig_3d = go.Figure()

    x0, y0, z0 = _build_lines(coords0, elements)
    fig_3d.add_trace(go.Scatter3d(
        x=x0, y=y0, z=z0, mode="lines",
        line=dict(color="gray", width=2, dash="dash"), name="Исходная схема", hoverinfo="skip"
    ))

    x1, y1, z1 = _build_lines(coords_vis, elements, target_cid=1)
    fig_3d.add_trace(go.Scatter3d(
        x=x1, y=y1, z=z1, mode="lines+markers",
        line=dict(color="royalblue", width=5), marker=dict(size=3, color="royalblue"), name="Нить 1 (деформ.)"
    ))

    x2, y2, z2 = _build_lines(coords_vis, elements, target_cid=2)
    fig_3d.add_trace(go.Scatter3d(
        x=x2, y=y2, z=z2, mode="lines+markers",
        line=dict(color="darkorange", width=5), marker=dict(size=3, color="darkorange"), name="Нить 2 (деформ.)"
    ))

    sup_mask = edited_nodes["X"] | edited_nodes["Y"] | edited_nodes["Z"]
    fig_3d.add_trace(go.Scatter3d(
        x=coords_vis[sup_mask, 0], y=coords_vis[sup_mask, 1], z=coords_vis[sup_mask, 2],
        mode="markers", marker=dict(size=7, color="red", symbol="diamond"), name="Опоры (закрепления)",
    ))

    if show_nums:
        fig_3d.add_trace(go.Scatter3d(
            x=coords_vis[:, 0], y=coords_vis[:, 1], z=coords_vis[:, 2],
            mode="text", text=[str(k + 1) for k in range(len(coords_vis))],
            textposition="top center", textfont=dict(size=10, color="black"), name="Номера узлов",
        ))

    fig_3d.update_layout(
        scene=dict(xaxis_title="X (м)", yaxis_title="Y (м)", zaxis_title="Z (м)", aspectmode="data"),
        height=500, margin=dict(l=0, r=0, b=0, t=20),
    )
    st.plotly_chart(fig_3d, use_container_width=True)

    st.subheader("Плоские 2D-эпюры продольных сил N и прогибов по осям X и Z")
    s1, dx1, dz1, sb1, nb1 = _cable_profile(coords0, disp, elements, df_elements, 1)
    s2, dx2, dz2, sb2, nb2 = _cable_profile(coords0, disp, elements, df_elements, 2)

    fig_2d = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            "Нить 1: Продольные силы N (кН)", "Нить 2: Продольные силы N (кН)",
            "Нить 1: Перемещения по оси X — ΔX (м)", "Нить 2: Перемещения по оси X — ΔX (м)",
            "Нить 1: Прогибы по оси Z — ΔZ (м)", "Нить 2: Прогибы по оси Z — ΔZ (м)",
        ),
        vertical_spacing=0.11, horizontal_spacing=0.08,
    )

    fig_2d.add_trace(go.Scatter(x=sb1, y=nb1, mode="lines", fill="tozeroy", line=dict(color="royalblue", width=2.5)), row=1, col=1)
    fig_2d.add_trace(go.Scatter(x=sb2, y=nb2, mode="lines", fill="tozeroy", line=dict(color="darkorange", width=2.5)), row=1, col=2)
    fig_2d.add_trace(go.Scatter(x=s1, y=dx1, mode="lines+markers", fill="tozeroy", line=dict(color="mediumseagreen", width=2.5), marker=dict(size=4)), row=2, col=1)
    fig_2d.add_trace(go.Scatter(x=s2, y=dx2, mode="lines+markers", fill="tozeroy", line=dict(color="mediumpurple", width=2.5), marker=dict(size=4)), row=2, col=2)
    fig_2d.add_trace(go.Scatter(x=s1, y=dz1, mode="lines+markers", fill="tozeroy", line=dict(color="teal", width=2.5), marker=dict(size=4)), row=3, col=1)
    fig_2d.add_trace(go.Scatter(x=s2, y=dz2, mode="lines+markers", fill="tozeroy", line=dict(color="crimson", width=2.5), marker=dict(size=4)), row=3, col=2)

    fig_2d.update_xaxes(title_text="Длина нити s (м)", showgrid=True)
    fig_2d.update_yaxes(title_text="N (кН)", row=1, col=1, showgrid=True)
    fig_2d.update_yaxes(title_text="N (кН)", row=1, col=2, showgrid=True)
    fig_2d.update_yaxes(title_text="ΔX (м)", row=2, col=1, showgrid=True)
    fig_2d.update_yaxes(title_text="ΔX (м)", row=2, col=2, showgrid=True)
    fig_2d.update_yaxes(title_text="ΔZ (м)", row=3, col=1, showgrid=True)
    fig_2d.update_yaxes(title_text="ΔZ (м)", row=3, col=2, showgrid=True)

    fig_2d.update_layout(height=820, showlegend=False, margin=dict(l=10, r=10, b=10, t=40))
    st.plotly_chart(fig_2d, use_container_width=True)

    st.subheader("Табличные результаты")
    t1, t2, t3 = st.tabs(["Усилия в стержнях", "Перемещения узлов", "Опорные реакции"])
    with t1:
        st.dataframe(df_elements, use_container_width=True, height=320)
    with t2:
        st.dataframe(pd.DataFrame({
            "Узел": np.arange(1, len(coords0) + 1),
            "ΔX (м)": np.round(disp[:, 0], 5),
            "ΔY (м)": np.round(disp[:, 1], 5),
            "ΔZ (м)": np.round(disp[:, 2], 5),
        }), use_container_width=True, height=320)
    with t3:
        st.dataframe(pd.DataFrame({
            "Узел": np.arange(1, len(coords0) + 1)[sup_mask],
            "Rx (кН)": np.round(reactions[sup_mask, 0], 4),
            "Ry (кН)": np.round(reactions[sup_mask, 1], 4),
            "Rz (кН)": np.round(reactions[sup_mask, 2], 4),
        }), use_container_width=True)
