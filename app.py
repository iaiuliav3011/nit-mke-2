import streamlit as st
import numpy as np
import pandas as pd
from part1 import SORTAMENT, generate_mesh, run_solver
from part2 import render_results

st.set_page_config(page_title="Расчёт двух нелинейных нитей", layout="wide")
st.title("Геометрически нелинейный расчёт системы двух нитей")

sheet1, sheet2 = st.tabs(["1. Исходные данные", "2. Результаты расчёта"])

with sheet1:
    st.header("1. Геометрия и разбиение нитей")
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.subheader("Первая нить")
        c1_s1, c1_s2, c1_s3 = st.columns(3)
        x1_s = c1_s1.number_input("Начало X1 (м)", value=0.0, step=1.0)
        y1_s = c1_s2.number_input("Начало Y1 (м)", value=0.0, step=1.0)
        z1_s = c1_s3.number_input("Начало Z1 (м)", value=0.0, step=1.0)
        c1_e1, c1_e2, c1_e3 = st.columns(3)
        x1_e = c1_e1.number_input("Конец X1 (м)", value=20.0, step=1.0)
        y1_e = c1_e2.number_input("Конец Y1 (м)", value=0.0, step=1.0)
        z1_e = c1_e3.number_input("Конец Z1 (м)", value=0.0, step=1.0)
        n_seg1 = st.number_input("На сколько частей разбита 1-я нить", min_value=1, max_value=100, value=20, step=1)
        p1_start = np.array([x1_s, y1_s, z1_s], dtype=float)
        p1_end = np.array([x1_e, y1_e, z1_e], dtype=float)
        L1 = float(np.linalg.norm(p1_end - p1_start))
        st.info(f"Длина 1-й нити: **{L1:.3f} м** | Шаг разбиения: **{L1 / n_seg1:.3f} м**")

    with col_c2:
        st.subheader("Вторая нить")
        c2_s1, c2_s2, c2_s3 = st.columns(3)
        x2_s = c2_s1.number_input("Начало X2 (м)", value=20.0, step=1.0)
        y2_s = c2_s2.number_input("Начало Y2 (м)", value=0.0, step=1.0)
        z2_s = c2_s3.number_input("Начало Z2 (м)", value=0.0, step=1.0)
        c2_e1, c2_e2, c2_e3 = st.columns(3)
        x2_e = c2_e1.number_input("Конец X2 (м)", value=20.0, step=1.0)
        y2_e = c2_e2.number_input("Конец Y2 (м)", value=20.0, step=1.0)
        z2_e = c2_e3.number_input("Конец Z2 (м)", value=0.0, step=1.0)
        n_seg2 = st.number_input("На сколько частей разбита 2-я нить", min_value=1, max_value=100, value=20, step=1)
        p2_start = np.array([x2_s, y2_s, z2_s], dtype=float)
        p2_end = np.array([x2_e, y2_e, z2_e], dtype=float)
        L2 = float(np.linalg.norm(p2_end - p2_start))
        st.info(f"Длина 2-й нити: **{L2:.3f} м** | Шаг разбиения: **{L2 / n_seg2:.3f} м**")

    coords0, elements, default_supports, joint_idx = generate_mesh(p1_start, p1_end, n_seg1, p2_start, p2_end, n_seg2)

    st.header("2. Узлы, закрепления и узловые нагрузки")
    st.caption("Для каждого узла доступны 6 флажков закреплений (учитываются связи **X, Y, Z**) и столбец узловой сосредоточенной нагрузки **Pz (кН)**.")
    geom_sig = (
        round(x1_s, 4), round(y1_s, 4), round(z1_s, 4), round(x1_e, 4), round(y1_e, 4), round(z1_e, 4), int(n_seg1),
        round(x2_s, 4), round(y2_s, 4), round(z2_s, 4), round(x2_e, 4), round(y2_e, 4), round(z2_e, 4), int(n_seg2)
    )
    node_rows = [
        {
            "Узел": idx + 1, "X (м)": round(pt[0], 4), "Y (м)": round(pt[1], 4), "Z (м)": round(pt[2], 4),
            "X": idx in default_supports, "Y": idx in default_supports, "Z": idx in default_supports,
            "UX": False, "UY": False, "UZ": False, "Pz (кН)": 0.0,
        }
        for idx, pt in enumerate(coords0)
    ]
    edited_nodes = st.data_editor(
        pd.DataFrame(node_rows), key=f"nodes_editor_{hash(geom_sig)}", use_container_width=True, height=260,
        disabled=["Узел", "X (м)", "Y (м)", "Z (м)"],
        column_config={
            "X": st.column_config.CheckboxColumn("X"), "Y": st.column_config.CheckboxColumn("Y"),
            "Z": st.column_config.CheckboxColumn("Z"), "UX": st.column_config.CheckboxColumn("UX"),
            "UY": st.column_config.CheckboxColumn("UY"), "UZ": st.column_config.CheckboxColumn("UZ"),
            "Pz (кН)": st.column_config.NumberColumn("Pz (кН)", format="%.3f"),
        }
    )

    st.header("3. Задание жёсткостей")
    stiff_mode = st.radio(
        "Вариант задания жёсткости:",
        ["Вариант 1: Выбор из сортамента", "Вариант 2: Ручной ввод характеристик EF (кН) и q (кН/м)"],
        horizontal=True
    )
    if stiff_mode == "Вариант 1: Выбор из сортамента":
        col_s1, col_s2 = st.columns([2, 1])
        prof = SORTAMENT[col_s1.selectbox("Выберите профиль / канат из сортамента:", list(SORTAMENT.keys()))]
        EF, q_self = prof["E"] * (prof["A_cm2"] * 1e-4), prof["q"]
        col_s2.metric("Жёсткость EF (кН)", f"{EF:,.1f}")
        st.caption(f"Площадь A = {prof['A_cm2']} см² | Собственный вес q = {q_self:.4f} кН/м")
    else:
        col_m1, col_m2 = st.columns(2)
        EF = col_m1.number_input("Продольная жёсткость EF (кН)", min_value=1.0, value=62800.0, step=1000.0, format="%.1f")
        q_self = col_m2.number_input("Собственный вес q (кН/м)", min_value=0.0, value=0.0242, step=0.001, format="%.4f")

    st.header("4. Нагрузки (сосредоточенная в узел и распределённые)")
    col_u1, col_u2 = st.columns(2)
    target_node = col_u1.number_input(
        "Номер узла для сосредоточенной силы Pz", min_value=1, max_value=len(coords0), value=int(joint_idx + 1), step=1
    )
    nodal_Pz = col_u2.number_input("Сосредоточенная нагрузка в узел Pz (кН)", value=-1.0, step=0.1, format="%.3f")

    col_l1, col_l2, col_l3 = st.columns(3)
    q1_ext = col_l1.number_input("Распределённая нагрузка на 1-ю нить q1 (кН/м)", value=-0.001, step=0.001, format="%.4f")
    q2_ext = col_l2.number_input("Распределённая нагрузка на 2-ю нить q2 (кН/м)", value=-0.001, step=0.001, format="%.4f")
    add_sw = col_l3.checkbox("Учесть собственный вес (согласно жёсткости) на обе нити", value=False)
    q1_tot = q1_ext - (q_self if add_sw else 0.0)
    q2_tot = q2_ext - (q_self if add_sw else 0.0)
    st.caption(f"Суммарная погонная нагрузка по Z: 1-я нить = **{q1_tot:.4f} кН/м**, 2-я нить = **{q2_tot:.4f} кН/м** | Узловая сила в узле №{int(target_node)}: **{nodal_Pz:.3f} кН**")

    st.header("5. Настройки нелинейного расчёта")
    col_n1, col_n2, col_n3 = st.columns(3)
    geom_nl = col_n1.checkbox("Геометрическая нелинейность", value=True)
    n_steps = col_n2.slider("Количество шагов (шаговый метод)", min_value=0, max_value=300, value=30)
    auto_step = col_n3.checkbox("Автоматический подбор шага", value=True)
    st.info("Все результаты (3D-модель, плоские 2D-эпюры и таблицы) отображаются на вкладке **«2. Результаты расчёта»** сверху.")

with sheet2:
    if L1 == 0 or L2 == 0:
        st.error("Длина каждой нити должна быть больше нуля.")
        st.stop()

    coords_def, disp, df_el, reactions, logs = run_solver(
        coords0, elements, edited_nodes, EF, q1_tot, q2_tot, int(target_node) - 1, nodal_Pz, geom_nl, n_steps, auto_step
    )
    render_results(coords0, elements, edited_nodes, disp, df_el, reactions, logs)
