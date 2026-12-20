import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from part2_scheme import _build_lines

def _cable_profile(disp, elements, df_elements, cable_id):
    sub = [(idx, i, j) for idx, (i, j, cid) in enumerate(elements) if cid == cable_id]
    n_ids = [sub[0][1] + 1]
    dx = [float(disp[sub[0][1], 0])]
    dz = [float(disp[sub[0][1], 2])]
    bx, by, mx, my, mt, nv = [], [], [], [], [], []
    for idx, i, j in sub:
        u1, u2 = i + 1, j + 1
        n_ids.append(u2)
        dx.append(float(disp[j, 0]))
        dz.append(float(disp[j, 2]))
        val = float(df_elements.loc[idx, "Усилие N (кН)"])
        nv.append(val)
        bx.extend([u1, u2, None])
        by.extend([val, val, None])
        mx.append(0.5 * (u1 + u2))
        my.append(val)
        mt.append(f"{val:.2f}")
    return n_ids, dx, dz, bx, by, mx, my, mt, nv

def render_results(coords0, elements, edited_nodes, disp, df_elements, reactions, logs):
    for msg in logs:
        st.warning(msg) if "⚠️" in msg else st.success(msg)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Макс. прогиб ΔZ (м)", f"{np.min(disp[:, 2]):.4f}")
    m2.metric("Макс. перемещение ΔX (м)", f"{np.max(np.abs(disp[:, 0])):.4f}")
    m3.metric("Макс. перемещение ΔY (м)", f"{np.max(np.abs(disp[:, 1])):.4f}")
    m4.metric("Макс. усилие N (кН)", f"{df_elements['Усилие N (кН)'].max():.3f}" if not df_elements.empty else "0.0")
    st.subheader("3D-модель деформированной системы нитей")
    vis_col1, vis_col2 = st.columns([1, 3])
    scale = vis_col1.slider("Масштаб отображения прогибов", 1.0, 50.0, 1.0, 0.5)
    show_nums = vis_col2.checkbox("Показывать номера узлов на 3D-схеме", value=False)
    coords_vis = coords0 + disp * scale
    fig_3d = go.Figure()
    x0, y0, z0 = _build_lines(coords0, elements)
    fig_3d.add_trace(go.Scatter3d(x=x0, y=y0, z=z0, mode="lines", line=dict(color="gray", width=2, dash="dash"), name="Исходная схема", hoverinfo="skip"))
    x1, y1, z1 = _build_lines(coords_vis, elements, target_cid=1)
    fig_3d.add_trace(go.Scatter3d(x=x1, y=y1, z=z1, mode="lines+markers", line=dict(color="royalblue", width=5), marker=dict(size=3, color="royalblue"), name="Нить 1 (деформ.)"))
    x2, y2, z2 = _build_lines(coords_vis, elements, target_cid=2)
    fig_3d.add_trace(go.Scatter3d(x=x2, y=y2, z=z2, mode="lines+markers", line=dict(color="darkorange", width=5), marker=dict(size=3, color="darkorange"), name="Нить 2 (деформ.)"))
    sup_mask = edited_nodes["X"] | edited_nodes["Y"] | edited_nodes["Z"]
    fig_3d.add_trace(go.Scatter3d(x=coords_vis[sup_mask, 0], y=coords_vis[sup_mask, 1], z=coords_vis[sup_mask, 2], mode="markers", marker=dict(size=7, color="red", symbol="diamond"), name="Опоры"))
    if show_nums:
        fig_3d.add_trace(go.Scatter3d(x=coords_vis[:, 0], y=coords_vis[:, 1], z=coords_vis[:, 2], mode="text", text=[str(k + 1) for k in range(len(coords_vis))], textposition="top center", textfont=dict(size=10, color="black"), name="Узлы"))
    fig_3d.update_layout(scene=dict(xaxis_title="X (м)", yaxis_title="Y (м)", zaxis_title="Z (м)", aspectmode="data"), height=480, margin=dict(l=0, r=0, b=0, t=20))
    st.plotly_chart(fig_3d, use_container_width=True)
    st.subheader("Плоские 2D-эпюры продольных сил N и прогибов по осям X и Z")
    show_vals = st.checkbox("Показывать числовые подписи на эпюрах", value=True)
    n1_ids, dx1, dz1, nb1_x, nb1_y, nm1_x, nm1_y, nm1_t, nv1 = _cable_profile(disp, elements, df_elements, 1)
    n2_ids, dx2, dz2, nb2_x, nb2_y, nm2_x, nm2_y, nm2_t, nv2 = _cable_profile(disp, elements, df_elements, 2)
    fig_2d = make_subplots(rows=3, cols=2, subplot_titles=("Нить 1: Силы N (кН)", "Нить 2: Силы N (кН)", "Нить 1: ΔX (м)", "Нить 2: ΔX (м)", "Нить 1: ΔZ (м)", "Нить 2: ΔZ (м)"), vertical_spacing=0.14, horizontal_spacing=0.08)
    fig_2d.add_trace(go.Scatter(x=nb1_x, y=nb1_y, mode="lines", fill="tozeroy", line=dict(color="royalblue", width=2.5)), row=1, col=1)
    fig_2d.add_trace(go.Scatter(x=nb2_x, y=nb2_y, mode="lines", fill="tozeroy", line=dict(color="darkorange", width=2.5)), row=1, col=2)
    if show_vals:
        fig_2d.add_trace(go.Scatter(x=nm1_x, y=nm1_y, mode="text", text=nm1_t, textposition="top center", textfont=dict(size=8, color="navy")), row=1, col=1)
        fig_2d.add_trace(go.Scatter(x=nm2_x, y=nm2_y, mode="text", text=nm2_t, textposition="top center", textfont=dict(size=8, color="saddlebrown")), row=1, col=2)
    mode_pts = "lines+markers+text" if show_vals else "lines+markers"
    fig_2d.add_trace(go.Scatter(x=n1_ids, y=dx1, mode=mode_pts, fill="tozeroy", line=dict(color="mediumseagreen", width=2.5), marker=dict(size=4), text=[f"{v:.4f}" for v in dx1], textposition="top center", textfont=dict(size=8, color="darkgreen")), row=2, col=1)
    fig_2d.add_trace(go.Scatter(x=n2_ids, y=dx2, mode=mode_pts, fill="tozeroy", line=dict(color="mediumpurple", width=2.5), marker=dict(size=4), text=[f"{v:.4f}" for v in dx2], textposition="top center", textfont=dict(size=8, color="indigo")), row=2, col=2)
    fig_2d.add_trace(go.Scatter(x=n1_ids, y=dz1, mode=mode_pts, fill="tozeroy", line=dict(color="teal", width=2.5), marker=dict(size=4), text=[f"{v:.4f}" for v in dz1], textposition="bottom center", textfont=dict(size=8, color="darkslategray")), row=3, col=1)
    fig_2d.add_trace(go.Scatter(x=n2_ids, y=dz2, mode=mode_pts, fill="tozeroy", line=dict(color="crimson", width=2.5), marker=dict(size=4), text=[f"{v:.4f}" for v in dz2], textposition="bottom center", textfont=dict(size=8, color="darkred")), row=3, col=2)
    fig_2d.update_xaxes(tickmode="linear", dtick=1, showgrid=True)
    fig_2d.update_xaxes(title_text=f"Узлы | N мин={min(nv1):.2f}, макс={max(nv1):.2f} кН", row=1, col=1)
    fig_2d.update_xaxes(title_text=f"Узлы | N мин={min(nv2):.2f}, макс={max(nv2):.2f} кН", row=1, col=2)
    fig_2d.update_xaxes(title_text=f"Узлы | ΔX мин={min(dx1):.4f}, макс={max(dx1):.4f} м", row=2, col=1)
    fig_2d.update_xaxes(title_text=f"Узлы | ΔX мин={min(dx2):.4f}, макс={max(dx2):.4f} м", row=2, col=2)
    fig_2d.update_xaxes(title_text=f"Узлы | ΔZ мин={min(dz1):.4f}, макс={max(dz1):.4f} м", row=3, col=1)
    fig_2d.update_xaxes(title_text=f"Узлы | ΔZ мин={min(dz2):.4f}, макс={max(dz2):.4f} м", row=3, col=2)
    fig_2d.update_layout(height=900, showlegend=False, margin=dict(l=10, r=10, b=20, t=40))
    st.plotly_chart(fig_2d, use_container_width=True)
    st.subheader("Табличные результаты")
    t1, t2, t3 = st.tabs(["Усилия в стержнях", "Перемещения узлов", "Опорные реакции"])
    with t1:
        st.dataframe(df_elements, use_container_width=True, height=320)
    with t2:
        st.dataframe(pd.DataFrame({"Узел": np.arange(1, len(coords0) + 1), "ΔX (м)": np.round(disp[:, 0], 5), "ΔY (м)": np.round(disp[:, 1], 5), "ΔZ (м)": np.round(disp[:, 2], 5)}), use_container_width=True, height=320)
    with t3:
        st.dataframe(pd.DataFrame({"Узел": np.arange(1, len(coords0) + 1)[sup_mask], "Rx (кН)": np.round(reactions[sup_mask, 0], 4), "Ry (кН)": np.round(reactions[sup_mask, 1], 4), "Rz (кН)": np.round(reactions[sup_mask, 2], 4)}), use_container_width=True)
