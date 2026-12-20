import numpy as np
import pandas as pd

SORTAMENT = {
    "Канат одинарной свивки Ø10 мм (ГОСТ 3062-80)": {"A_cm2": 0.588, "E": 1.3e8, "q": 0.0049, "Ny": 75.0},
    "Канат одинарной свивки Ø15 мм (ГОСТ 3063-80)": {"A_cm2": 1.320, "E": 1.3e8, "q": 0.0110, "Ny": 168.0},
    "Канат двойной свивки Ø20 мм (ГОСТ 7668-80)": {"A_cm2": 1.850, "E": 1.1e8, "q": 0.0155, "Ny": 215.0},
    "Канат двойной свивки Ø28 мм (ГОСТ 7668-80)": {"A_cm2": 3.620, "E": 1.1e8, "q": 0.0305, "Ny": 420.0},
    "Круг стальной Ø16 мм С245 (ГОСТ 2590-2006)": {"A_cm2": 2.011, "E": 2.06e8, "q": 0.0155, "Ny": 49.3},
    "Круг стальной Ø20 мм С245 (ГОСТ 2590-2006)": {"A_cm2": 3.142, "E": 2.06e8, "q": 0.0242, "Ny": 77.0},
    "Круг стальной Ø25 мм С345 (ГОСТ 2590-2006)": {"A_cm2": 4.909, "E": 2.06e8, "q": 0.0378, "Ny": 169.4},
}


def generate_mesh(p1_s, p1_e, n1, p2_s, p2_e, n2, tol=1e-4):
    pts1 = np.linspace(p1_s, p1_e, int(n1) + 1)
    pts2 = np.linspace(p2_s, p2_e, int(n2) + 1)
    nodes = []

    def get_or_add(pt):
        for idx, ex in enumerate(nodes):
            if np.linalg.norm(pt - ex) < tol:
                return idx
        nodes.append(pt.copy())
        return len(nodes) - 1

    map1 = [get_or_add(pt) for pt in pts1]
    map2 = [get_or_add(pt) for pt in pts2]
    elements = [(map1[k], map1[k + 1], 1) for k in range(int(n1))] + [
        (map2[k], map2[k + 1], 2) for k in range(int(n2))
    ]
    ends = [map1[0], map1[-1], map2[0], map2[-1]]
    supports = [idx for idx in set(ends) if ends.count(idx) == 1]
    return np.array(nodes, dtype=float), elements, supports


def run_solver(coords0, elements, df_nodes, EF, Ny, q1, q2, geom_nl, phys_nl, steps, adaptive):
    n_nodes = len(coords0)
    ndof = 3 * n_nodes
    fixed = []
    for idx, r in df_nodes.iterrows():
        if r["X"]:
            fixed.append(3 * idx)
        if r["Y"]:
            fixed.append(3 * idx + 1)
        if r["Z"]:
            fixed.append(3 * idx + 2)
    free = np.setdiff1d(np.arange(ndof), fixed)
    if len(free) == 0:
        return coords0, np.zeros_like(coords0), pd.DataFrame(), np.zeros((n_nodes, 3)), ["Все узлы закреплены."]

    L0_list = [np.linalg.norm(coords0[j] - coords0[i]) for i, j, _ in elements]
    F_tot = np.zeros(ndof)
    for idx, r in df_nodes.iterrows():
        F_tot[3 * idx + 2] += float(r["Pz (кН)"])
    for idx, (i, j, cid) in enumerate(elements):
        fn = 0.5 * (q1 if cid == 1 else q2) * L0_list[idx]
        F_tot[3 * i + 2] += fn
        F_tot[3 * j + 2] += fn

    def assemble(u_vec):
        coords = coords0 + u_vec.reshape((n_nodes, 3)) if geom_nl else coords0
        K_tan = np.zeros((ndof, ndof))
        F_int = np.zeros(ndof)
        res = []
        for idx, (i, j, cid) in enumerate(elements):
            L0 = L0_list[idx]
            e0 = (coords0[j] - coords0[i]) / L0
            if geom_nl:
                vec = coords[j] - coords[i]
                L = np.linalg.norm(vec)
                e = vec / L
                eps = (L - L0) / L0
            else:
                L, e = L0, e0
                eps = np.dot(u_vec[3 * j: 3 * j + 3] - u_vec[3 * i: 3 * i + 3], e0) / L0

            if phys_nl:
                if eps <= 0.0:
                    N, EA_t, st_txt = 0.0, 1e-5, "Выключен (провисание)"
                elif eps <= Ny / EF:
                    N, EA_t, st_txt = EF * eps, EF, "Растяжение (упруго)"
                else:
                    N, EA_t, st_txt = Ny + 0.01 * EF * (eps - Ny / EF), 0.01 * EF, "Пластичность"
            else:
                if geom_nl and eps < 0.0:
                    N, EA_t, st_txt = 0.0, 1e-5, "Провисание (N=0)"
                else:
                    N, EA_t = EF * eps, EF
                    st_txt = "Растяжение" if N >= 0 else "Сжатие"

            f_el = N * e
            dofs = [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
            F_int[dofs[:3]] -= f_el
            F_int[dofs[3:]] += f_el
            eeT = np.outer(e, e)
            kb = ((EA_t / L0) * eeT + (max(N, 1e-4) / L) * (np.eye(3) - eeT)) if geom_nl else ((EA_t / L0) * eeT + 1e-4 * np.eye(3))
            K_tan[np.ix_(dofs, dofs)] += np.block([[kb, -kb], [-kb, kb]])
            res.append({"Стержень": idx + 1, "Нить": f"Нить {cid}", "Узлы": f"{i + 1} – {j + 1}", "L0 (м)": round(L0, 4), "L кон. (м)": round(L, 4), "Усилие N (кН)": round(N, 4), "Состояние": st_txt})
        return K_tan, F_int, res

    u = np.zeros(ndof)
    logs = []
    if steps == 0 or (not geom_nl and not phys_nl):
        K0, _, _ = assemble(u)
        u[free] = np.linalg.solve(K0[np.ix_(free, free)], F_tot[free])
        _, F_fin, res = assemble(u)
        logs.append("Выполнен линейный расчёт (шагов = 0).")
    else:
        lam, dlam_b, acc = 0.0, 1.0 / steps, 0
        dlam = dlam_b
        while lam < 1.0 - 1e-9:
            dlam = min(dlam, 1.0 - lam)
            lam_t = lam + dlam
            u_t = u.copy()
            ok = False
            for it in range(1, 35):
                Kt, Fi, _ = assemble(u_t)
                R = lam_t * F_tot - Fi
                rn = np.linalg.norm(R[free])
                if rn < 1e-6 * max(np.linalg.norm(lam_t * F_tot[free]), 1.0) or rn < 1e-7:
                    ok = True
                    break
                try:
                    u_t[free] += np.linalg.solve(Kt[np.ix_(free, free)], R[free])
                except np.linalg.LinAlgError:
                    break
            if ok:
                u, lam, acc = u_t, lam_t, acc + 1
                if adaptive and it <= 4 and dlam < dlam_b:
                    dlam = min(dlam_b, dlam * 1.5)
            elif adaptive:
                dlam *= 0.5
                if dlam < 1e-6:
                    logs.append(f"⚠️ Остановка на λ = {lam:.3f}: шаг слишком мал.")
                    break
            else:
                logs.append(f"⚠️ Шаг λ = {lam_t:.3f} не сошёлся.")
                u, lam = u_t, lam_t
        _, F_fin, res = assemble(u)
        logs.append(f"Выполнено шагов: {acc} (уровень нагрузки λ = {lam:.3f}).")

    return coords0 + u.reshape((n_nodes, 3)), u.reshape((n_nodes, 3)), pd.DataFrame(res), F_fin.reshape((n_nodes, 3)), logs
