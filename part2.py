import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go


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
    scale = vis_col1.slider("Масштаб прогибов", 1.0, 50.0, 1.0, 0.5)
    show_nums = vis_col2.checkbox("Показывать номера узлов на схеме", value=True)

    coords_vis = coords0 + disp * scale
    fig = go.Figure()

    for idx, (i, j, _) in enumerate(elements):
        fig.add_trace(go.Scatter3d(
            x=[coords0[i, 0], coords0[j, 0]],
            y=[coords0[i, 1], coords0[j, 1]],
            z=[coords0[i, 2], coords0[j, 2]],
            mode="lines",
            line=dict(color="gray", width=2, dash="dash"),
            name="Исходная схема" if idx == 0 else None,
            showlegend=(idx == 0),
            hoverinfo="skip",
        ))

    for idx, (i, j, cid) in enumerate(elements):
        color = "royalblue" if cid == 1 else "darkorange"
        name = "Нить 1 (деформ.)" if cid == 1 else "Нить 2 (деформ.)"
        show_leg = (idx == 0) or (cid == 2 and elements[idx - 1][2] == 1)
        fig.add_trace(go.Scatter3d(
            x=[coords_vis[i, 0], coords_vis[j, 0]],
            y=[coords_vis[i, 1], coords_vis[j, 1]],
            z=[coords_vis[i, 2], coords_vis[j, 2]],
            mode="lines+markers",
            line=dict(color=color, width=5),
            marker=dict(size=3, color=color),
            name=name,
            showlegend=show_leg,
        ))

    sup_mask = edited_nodes["X"] | edited_nodes["Y"] | edited_nodes["Z"]
    fig.add_trace(go.Scatter3d(
        x=coords_vis[sup_mask, 0],
        y=coords_vis[sup_mask, 1],
        z=coords_vis[sup_mask, 2],
        mode="markers",
        marker=dict(size=7, color="red", symbol="diamond"),
        name="Опоры (закрепления)",
    ))

    if show_nums:
        fig.add_trace(go.Scatter3d(
            x=coords_vis[:, 0],
            y=coords_vis[:, 1],
            z=coords_vis[:, 2],
            mode="text",
            text=[str(k + 1) for k in range(len(coords_vis))],
            textposition="top center",
            textfont=dict(size=10, color="black"),
            name="Номера узлов",
        ))

    fig.update_layout(
        scene=dict(xaxis_title="X (м)", yaxis_title="Y (м)", zaxis_title="Z (м)", aspectmode="data"),
        height=560,
        margin=dict(l=0, r=0, b=0, t=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    tab1, tab2, tab3 = st.tabs(["Усилия в стержнях", "Перемещения узлов", "Опорные реакции"])
    with tab1:
        st.dataframe(df_elements, use_container_width=True, height=350)
    with tab2:
        st.dataframe(pd.DataFrame({
            "Узел": np.arange(1, len(coords0) + 1),
            "ΔX (м)": np.round(disp[:, 0], 5),
            "ΔY (м)": np.round(disp[:, 1], 5),
            "ΔZ (м)": np.round(disp[:, 2], 5),
        }), use_container_width=True, height=350)
    with tab3:
        st.dataframe(pd.DataFrame({
            "Узел": np.arange(1, len(coords0) + 1)[sup_mask],
            "Rx (кН)": np.round(reactions[sup_mask, 0], 4),
            "Ry (кН)": np.round(reactions[sup_mask, 1], 4),
            "Rz (кН)": np.round(reactions[sup_mask, 2], 4),
        }), use_container_width=True)
