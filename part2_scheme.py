import streamlit as st
import numpy as np
import plotly.graph_objects as go

def _build_lines(pts, elements, target_cid=None):
    xs, ys, zs = [], [], []
    for i, j, cid in elements:
        if target_cid is None or cid == target_cid:
            xs.extend([pts[i, 0], pts[j, 0], None])
            ys.extend([pts[i, 1], pts[j, 1], None])
            zs.extend([pts[i, 2], pts[j, 2], None])
    return xs, ys, zs

def render_design_scheme(coords0, elements, edited_nodes, q1_tot, q2_tot, target_node_idx, nodal_Pz):
    st.subheader("Расчётная схема с закреплениями и нагрузками")
    span = max(float(np.max(np.ptp(coords0, axis=0))), 1.0)
    arrow_len = 0.14 * span
    fig_sch = go.Figure()
    x1, y1, z1 = _build_lines(coords0, elements, target_cid=1)
    fig_sch.add_trace(go.Scatter3d(x=x1, y=y1, z=z1, mode="lines+markers", line=dict(color="royalblue", width=5), marker=dict(size=4, color="royalblue"), name="Нить 1"))
    x2, y2, z2 = _build_lines(coords0, elements, target_cid=2)
    fig_sch.add_trace(go.Scatter3d(x=x2, y=y2, z=z2, mode="lines+markers", line=dict(color="darkorange", width=5), marker=dict(size=4, color="darkorange"), name="Нить 2"))
    fig_sch.add_trace(go.Scatter3d(x=coords0[:, 0], y=coords0[:, 1], z=coords0[:, 2], mode="text", text=[str(k + 1) for k in range(len(coords0))], textposition="bottom center", textfont=dict(size=9, color="black"), name="Номера узлов"))
    sup_x, sup_y, sup_z, sup_txt = [], [], [], []
    for idx, row in edited_nodes.iterrows():
        locks = [ax for ax in ("X", "Y", "Z") if row[ax]]
        if locks:
            sup_x.append(coords0[idx, 0])
            sup_y.append(coords0[idx, 1])
            sup_z.append(coords0[idx, 2])
            sup_txt.append(f"Узел {idx + 1} ({','.join(locks)})")
    if sup_x:
        fig_sch.add_trace(go.Scatter3d(x=sup_x, y=sup_y, z=sup_z, mode="markers+text", marker=dict(size=8, color="red", symbol="diamond"), text=sup_txt, textposition="top center", textfont=dict(size=10, color="darkred"), name="Опоры"))
    for cid, q_val, col_q in [(1, q1_tot, "teal"), (2, q2_tot, "goldenrod")]:
        if abs(q_val) > 1e-9:
            sign_q = 1.0 if q_val > 0 else -1.0
            qx, qy, qz, cx, cy, cz = [], [], [], [], [], []
            for i, j, el_cid in elements:
                if el_cid == cid:
                    xm, ym, zm = 0.5 * (coords0[i] + coords0[j])
                    z_tail = zm - sign_q * arrow_len
                    qx.extend([xm, xm, None])
                    qy.extend([ym, ym, None])
                    qz.extend([z_tail, zm, None])
                    cx.append(xm)
                    cy.append(ym)
                    cz.append(zm)
            fig_sch.add_trace(go.Scatter3d(x=qx, y=qy, z=qz, mode="lines", line=dict(color=col_q, width=2), name=f"Нагрузка q{cid} = {q_val:.4f} кН/м"))
            fig_sch.add_trace(go.Scatter3d(x=cx, y=cy, z=cz, mode="markers", marker=dict(size=3, color=col_q), showlegend=False, hoverinfo="skip"))
    nodal_forces = {}
    for idx, row in edited_nodes.iterrows():
        val = float(row["Pz (кН)"])
        if abs(val) > 1e-9:
            nodal_forces[idx] = nodal_forces.get(idx, 0.0) + val
    if 0 <= target_node_idx < len(coords0) and abs(nodal_Pz) > 1e-9:
        nodal_forces[target_node_idx] = nodal_forces.get(target_node_idx, 0.0) + float(nodal_Pz)
    if nodal_forces:
        px, py, pz, tx, ty, tz, t_labels = [], [], [], [], [], [], []
        for n_idx, p_val in nodal_forces.items():
            sign_p = 1.0 if p_val > 0 else -1.0
            x0, y0, z0 = coords0[n_idx]
            z_tail = z0 - sign_p * (arrow_len * 1.8)
            px.extend([x0, x0, None])
            py.extend([y0, y0, None])
            pz.extend([z_tail, z0, None])
            tx.append(x0)
            ty.append(y0)
            tz.append(z_tail)
            t_labels.append(f"Pz = {p_val:.2f} кН (узел {n_idx + 1})")
        fig_sch.add_trace(go.Scatter3d(x=px, y=py, z=pz, mode="lines", line=dict(color="crimson", width=5), name="Сила Pz"))
        fig_sch.add_trace(go.Scatter3d(x=tx, y=ty, z=tz, mode="text", text=t_labels, textposition="top center", textfont=dict(size=11, color="crimson"), showlegend=False))
    fig_sch.update_layout(scene=dict(xaxis_title="X (м)", yaxis_title="Y (м)", zaxis_title="Z (м)", aspectmode="data"), height=460, margin=dict(l=0, r=0, b=0, t=20))
    st.plotly_chart(fig_sch, use_container_width=True)
