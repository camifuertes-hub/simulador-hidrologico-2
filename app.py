# -*- coding: utf-8 -*-
"""
Simulador Regional de Caudales Máximos + Verificación Hidráulica — Valle de Aburrá
===================================================================================
Módulo 1 (Hidrología): regresiones OLS log-log calibradas con 571 registros
depurados de la base de quebradas SMA-UORH. Tr base: 100 años.
  E1: Q100 = 22.505 · A^0.7397                          (R²=0.908, n=571, σlog=0.4422)
  E2: Q100 = 14.291 · A^0.7615 · S^0.1686               (R²aj=0.932, n=488, σlog=0.3808)
  E3: Q100 = 5.100e-4 · A^0.8059 · S^0.1646 · CN^2.2819 (R²aj=0.947, n=433, σlog=0.3347)
Escalamiento a otros Tr: Gumbel normalizada con CV explícito.

Módulo 2 (Hidráulica): capacidad por Manning en flujo uniforme para secciones
rectangular, trapezoidal, triangular y circular; profundidad normal por bisección,
número de Froude, velocidades admisibles de referencia, borde libre y factor de
obstrucción. Verificación de suficiencia contra el caudal de diseño (central y
límite superior de la banda 90 %).
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Q100 Regional + Hidráulica — Valle de Aburrá",
                   page_icon="💧", layout="wide")

Z90 = 1.645   # cuantil normal bilateral 90 %
G = 9.81      # m/s²

# ======================= NÚCLEO DE CÁLCULO =======================
# (funciones puras, sin dependencias de Streamlit — testeables)

MODELOS = {
    "E1 — Univariado (Área)": {
        "f": lambda A, S, CN: 22.505 * A**0.7397,
        "sigma": 0.4422, "duan": 1.0859, "n": 571, "r2": "R² = 0.908",
    },
    "E2 — Bivariado (Área + Pendiente)": {
        "f": lambda A, S, CN: 14.291 * A**0.7615 * S**0.1686,
        "sigma": 0.3808, "duan": 1.0693, "n": 488, "r2": "R²aj = 0.932",
    },
    "E3 — Multivariado (Área + Pendiente + CN)": {
        "f": lambda A, S, CN: 5.100e-4 * A**0.8059 * S**0.1646 * CN**2.2819,
        "sigma": 0.3347, "duan": 1.0557, "n": 433, "r2": "R²aj = 0.947",
    },
}

TR_VALUES = [2.33, 5, 10, 25, 50, 100, 200, 500]


def factor_gumbel(tr, cv):
    """Q(Tr)/Q100 según Gumbel normalizada (media=1, CV explícito)."""
    y = lambda T: -np.log(-np.log(1.0 - 1.0 / T))
    mu = 1.0 - 0.45005 * cv
    beta = 0.77970 * cv
    return (mu + beta * y(tr)) / (mu + beta * y(100.0))


def geometria(seccion, y, dims):
    """Devuelve (A, P, T) de la sección para lámina y [m]. dims: dict."""
    if y <= 0:
        return 0.0, 1e-9, 1e-9
    if seccion == "Rectangular":
        b = dims["b"]
        return b * y, b + 2 * y, b
    if seccion == "Trapezoidal":
        b, z = dims["b"], dims["z"]
        return (b + z * y) * y, b + 2 * y * np.sqrt(1 + z**2), b + 2 * z * y
    if seccion == "Triangular":
        z = dims["z"]
        return z * y**2, 2 * y * np.sqrt(1 + z**2), 2 * z * y
    if seccion == "Circular":
        D = dims["D"]
        y = min(y, D * 0.9999)
        th = 2 * np.arccos(1 - 2 * y / D)
        A = D**2 / 8 * (th - np.sin(th))
        P = D * th / 2
        T = max(D * np.sin(th / 2), 1e-9)
        return A, P, T
    raise ValueError(seccion)


def q_manning(seccion, y, dims, n, S0):
    """Caudal de Manning [m³/s] para lámina y."""
    A, P, _ = geometria(seccion, y, dims)
    if A <= 0:
        return 0.0
    R = A / P
    return (1.0 / n) * A * R ** (2.0 / 3.0) * np.sqrt(S0)


def y_max_monotono(seccion, dims):
    """Lámina máxima del tramo monótono de Q(y).
    Circular: Q crece hasta y/D≈0.938 y luego decrece; se acota ahí."""
    if seccion == "Circular":
        return 0.938 * dims["D"]
    return dims["H"]


def prof_normal(seccion, Qd, dims, n, S0, tol=1e-6, itmax=200):
    """Profundidad normal por bisección en el tramo monótono.
    Retorna y_n o None si Qd excede la capacidad geométrica máxima."""
    y_hi = y_max_monotono(seccion, dims)
    if Qd > q_manning(seccion, y_hi, dims, n, S0):
        return None
    y_lo = 1e-6
    for _ in range(itmax):
        y_m = 0.5 * (y_lo + y_hi)
        if q_manning(seccion, y_m, dims, n, S0) < Qd:
            y_lo = y_m
        else:
            y_hi = y_m
        if y_hi - y_lo < tol:
            break
    return 0.5 * (y_lo + y_hi)


def froude(seccion, y, dims, Q):
    """Número de Froude Fr = V / sqrt(g·A/T)."""
    A, _, T = geometria(seccion, y, dims)
    if A <= 0:
        return np.nan
    V = Q / A
    return V / np.sqrt(G * A / T)

# ===================== FIN NÚCLEO DE CÁLCULO =====================

RUGOSIDADES = {
    "Concreto liso (n=0.013)": (0.013, 6.0),
    "Concreto rugoso / mampostería (n=0.017)": (0.017, 5.0),
    "Gavión revestido (n=0.025)": (0.025, 4.0),
    "Cauce natural limpio (n=0.030)": (0.030, 2.5),
    "Cauce natural con vegetación (n=0.040)": (0.040, 1.8),
    "Personalizado": (None, None),
}

# ------------------------- Barra lateral (hidrología) -------------------------
st.sidebar.header("Parámetros de la cuenca")
A_km2 = st.sidebar.number_input("Área de la cuenca A [km²]", 0.01, 507.0, 5.0, 0.1,
                                format="%.2f", help="Rango de calibración: 0.01–507 km².")
S_pct = st.sidebar.number_input("Pendiente del cauce S [%]", 0.4, 65.0, 15.0, 0.5,
                                format="%.1f", help="Rango de calibración: 0.4–65 %. E2 y E3.")
CN = st.sidebar.number_input("Número de Curva CN [-]", 67, 99, 85, 1,
                             help="Rango: 67–99. Solo E3; idealmente de estudio.")
st.sidebar.header("Periodo de retorno")
CV = st.sidebar.slider("Coef. de variación regional CV [-]", 0.30, 0.70, 0.50, 0.05,
                       help="Gumbel normalizada. CV=0.5 provisional hasta calibrar con SIATA/EPM.")
st.sidebar.header("Opciones estadísticas")
usar_duan = st.sidebar.checkbox("Corrección de Duan (mediana → media)", value=False)
modelo_banda = st.sidebar.selectbox("Modelo con banda de predicción 90 %",
                                    list(MODELOS.keys()), index=1)

# ------------------------- Cálculo hidrológico -------------------------
resultados = {}
for nombre, m in MODELOS.items():
    q100 = m["f"](A_km2, S_pct, CN) * (m["duan"] if usar_duan else 1.0)
    lo, hi = np.exp(-Z90 * m["sigma"]), np.exp(Z90 * m["sigma"])
    filas = [{"Tr": tr, "Q": q100 * factor_gumbel(tr, CV),
              "Q_lo": q100 * factor_gumbel(tr, CV) * lo,
              "Q_hi": q100 * factor_gumbel(tr, CV) * hi} for tr in TR_VALUES]
    resultados[nombre] = pd.DataFrame(filas)

st.title("💧 Simulador Regional Q(Tr) + Verificación Hidráulica — Valle de Aburrá")
st.caption("Regresiones OLS log-log (571 registros depurados, Tr base 100 años) + verificación de "
           "capacidad por Manning. Las ecuaciones predicen la **mediana**; reportar siempre la banda.")

tab_h, tab_q, tab_lim = st.tabs(["🌧️ Hidrología regional", "🚰 Verificación hidráulica",
                                 "⚠️ Límites de validez"])

# =============================== TAB HIDROLOGÍA ===============================
with tab_h:
    c1, c2, c3 = st.columns(3)
    for col, (nombre, m) in zip((c1, c2, c3), MODELOS.items()):
        df_m = resultados[nombre]
        q100 = float(df_m.loc[df_m.Tr == 100, "Q"].iloc[0])
        qlo = float(df_m.loc[df_m.Tr == 100, "Q_lo"].iloc[0])
        qhi = float(df_m.loc[df_m.Tr == 100, "Q_hi"].iloc[0])
        col.metric(nombre.split("—")[0].strip() + f"  ({m['r2']}, n={m['n']})",
                   f"{q100:,.1f} m³/s", f"IC90%: {qlo:,.1f} – {qhi:,.1f}", delta_color="off")

    fig = go.Figure()
    colores = {"E1": "#8e44ad", "E2": "#1f77b4", "E3": "#d62728"}
    db = resultados[modelo_banda]
    fig.add_trace(go.Scatter(x=list(db.Tr) + list(db.Tr[::-1]),
                             y=list(db.Q_hi) + list(db.Q_lo[::-1]),
                             fill="toself", fillcolor="rgba(31,119,180,0.15)",
                             line=dict(width=0), hoverinfo="skip",
                             name=f"Banda 90 % ({modelo_banda.split(' ')[0]})"))
    for nombre, df_m in resultados.items():
        key = nombre.split(" ")[0]
        fig.add_trace(go.Scatter(x=df_m.Tr, y=df_m.Q, mode="lines+markers", name=nombre,
                                 line=dict(color=colores[key], width=2.5), marker=dict(size=7)))
    fig.add_vline(x=500, line_dash="dot", line_color="gray")
    fig.add_annotation(x=np.log10(500), y=1.02, yref="paper", showarrow=False,
                       text="Q500: solo verificación (extrapola el soporte de datos)",
                       font=dict(size=10, color="gray"))
    fig.update_layout(template="plotly_white",
                      xaxis=dict(title="Periodo de retorno Tr [años]", type="log",
                                 tickvals=TR_VALUES, ticktext=[str(t) for t in TR_VALUES]),
                      yaxis=dict(title="Caudal Q [m³/s]"),
                      title=f"Respuesta hidrológica — A={A_km2} km², S={S_pct} %, CN={CN}, CV={CV}",
                      legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5,
                                  font=dict(size=11)),
                      margin=dict(l=40, r=40, t=110, b=40), hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📋 Resultados numéricos"):
        tabla = pd.DataFrame({"Tr [años]": TR_VALUES})
        for nombre, df_m in resultados.items():
            key = nombre.split(" ")[0]
            tabla[f"{key} — Q [m³/s]"] = df_m.Q.round(1).values
            tabla[f"{key} — IC90%"] = [f"{l:,.1f} – {h:,.1f}"
                                       for l, h in zip(df_m.Q_lo, df_m.Q_hi)]
        st.dataframe(tabla, hide_index=True, use_container_width=True)
        st.caption(f"Factor Gumbel con CV = {CV}. Duan: "
                   f"{'activada' if usar_duan else 'desactivada (mediana)'}.")

# =============================== TAB HIDRÁULICA ===============================
with tab_q:
    st.subheader("Caudal de diseño a verificar")
    cq1, cq2, cq3, cq4 = st.columns(4)
    fuente_q = cq1.radio("Fuente del caudal", ["Modelo regional", "Manual"], horizontal=False)
    if fuente_q == "Modelo regional":
        mod_sel = cq2.selectbox("Modelo", list(MODELOS.keys()), index=1, key="mod_hid")
        tr_sel = cq3.select_slider("Tr de diseño [años]", options=TR_VALUES, value=100)
        estim = cq4.selectbox("Estimador", ["Mediana (central)",
                                            "Límite superior banda 90 %"], index=0)
        df_sel = resultados[mod_sel]
        Qd = float(df_sel.loc[df_sel.Tr == tr_sel, "Q"].iloc[0])
        sigma_sel = MODELOS[mod_sel]["sigma"]
        Qd_sup = Qd * float(np.exp(Z90 * sigma_sel))
        if estim.startswith("Límite"):
            Qd = Qd_sup
        st.info(f"**Q de diseño = {Qd:,.2f} m³/s**  (Tr={tr_sel} años, {mod_sel.split('—')[0].strip()}, "
                f"{estim.lower()}). Límite superior banda 90 %: {Qd_sup:,.2f} m³/s.")
    else:
        Qd = cq2.number_input("Q de diseño [m³/s]", 0.01, 5000.0, 20.0, 0.5, format="%.2f")
        Qd_sup = None
        st.info(f"**Q de diseño (manual) = {Qd:,.2f} m³/s.** Sin banda asociada.")

    st.subheader("Sección hidráulica")
    cs1, cs2, cs3 = st.columns(3)
    seccion = cs1.selectbox("Tipo de sección", ["Rectangular", "Trapezoidal",
                                                "Triangular", "Circular"])
    dims = {}
    if seccion == "Rectangular":
        dims["b"] = cs2.number_input("Base b [m]", 0.10, 30.0, 3.0, 0.1, format="%.2f")
        dims["H"] = cs3.number_input("Altura total H [m]", 0.10, 10.0, 2.0, 0.1, format="%.2f")
    elif seccion == "Trapezoidal":
        dims["b"] = cs2.number_input("Base menor b [m]", 0.10, 30.0, 2.0, 0.1, format="%.2f")
        dims["H"] = cs3.number_input("Altura total H [m]", 0.10, 10.0, 2.0, 0.1, format="%.2f")
        dims["z"] = cs1.number_input("Talud z [H:1V]", 0.25, 4.0, 1.5, 0.25, format="%.2f")
    elif seccion == "Triangular":
        dims["z"] = cs2.number_input("Talud z [H:1V]", 0.25, 4.0, 1.5, 0.25, format="%.2f")
        dims["H"] = cs3.number_input("Altura total H [m]", 0.10, 10.0, 1.5, 0.1, format="%.2f")
    else:
        dims["D"] = cs2.number_input("Diámetro D [m]", 0.30, 6.0, 1.5, 0.1, format="%.2f")

    ch1, ch2, ch3, ch4 = st.columns(4)
    mat = ch1.selectbox("Revestimiento (Manning n)", list(RUGOSIDADES.keys()))
    n_def, v_adm = RUGOSIDADES[mat]
    if n_def is None:
        n_man = ch2.number_input("n de Manning [-]", 0.010, 0.100, 0.015, 0.001, format="%.3f")
        v_adm = ch2.number_input("V admisible de referencia [m/s]", 0.5, 12.0, 5.0, 0.5)
    else:
        n_man = n_def
        ch2.metric("n de Manning", f"{n_man:.3f}")
    S0_pct = ch3.number_input("Pendiente longitudinal del tramo S₀ [%]", 0.05, 30.0, 2.0, 0.05,
                              format="%.2f",
                              help="Pendiente local del tramo de la estructura (Manning), "
                                   "no la pendiente media del cauce de la cuenca.")
    S0 = S0_pct / 100.0
    if seccion == "Circular":
        rel_llenado = ch4.slider("Lámina máx. de diseño y/D [-]", 0.50, 0.938, 0.85, 0.01,
                                 help="Práctica usual 0.80–0.93. Q máximo físico en y/D≈0.938.")
        y_dis = rel_llenado * dims["D"]
        y_fis = 0.938 * dims["D"]
    else:
        BL = ch4.number_input("Borde libre BL [m]", 0.0, 2.0, 0.30, 0.05, format="%.2f")
        y_dis = dims["H"] - BL
        y_fis = dims["H"]
    f_obst = st.slider("Reducción de capacidad por obstrucción/palizadas [%]", 0, 50, 0, 5,
                       help="Factor de seguridad operativo para quebradas torrenciales con "
                            "transporte de escombros y sedimentos. Simplificación: reduce la "
                            "capacidad Manning en el porcentaje indicado (equivale a verificar "
                            "la lámina con Q/(1−f)); no modela la geometría de la obstrucción.")

    if y_dis <= 0:
        st.error("El borde libre consume toda la altura de la sección: y de diseño ≤ 0. Ajustar H o BL.")
    else:
        # Capacidades
        Qcap_dis = q_manning(seccion, y_dis, dims, n_man, S0) * (1 - f_obst / 100.0)
        Qcap_fis = q_manning(seccion, y_fis, dims, n_man, S0) * (1 - f_obst / 100.0)
        # Profundidad normal para el caudal de diseño (sobre capacidad ya reducida)
        Qd_equiv = Qd / (1 - f_obst / 100.0)  # lámina que ocuparía el Q con sección obstruida
        y_n = prof_normal(seccion, Qd_equiv, dims, n_man, S0)

        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Q capacidad (con BL y obstrucción)", f"{Qcap_dis:,.2f} m³/s")
        r2.metric("Q capacidad física máxima", f"{Qcap_fis:,.2f} m³/s")
        util = 100 * Qd / Qcap_dis if Qcap_dis > 0 else np.inf
        r3.metric("Utilización Q/Qcap", f"{util:,.0f} %")
        if y_n is not None:
            A_n, _, _ = geometria(seccion, y_n, dims)
            V_n = Qd_equiv / A_n
            Fr_n = froude(seccion, y_n, dims, Qd_equiv)
            r4.metric("Profundidad normal yₙ", f"{y_n:,.2f} m")
            r5.metric("Velocidad · Froude", f"{V_n:,.2f} m/s · Fr={Fr_n:,.2f}")
        else:
            V_n, Fr_n = None, None
            r4.metric("Profundidad normal yₙ", "excede sección")
            r5.metric("Velocidad · Froude", "—")

        # Veredicto principal
        if y_n is not None and y_n <= y_dis:
            st.success(f"✅ **SUFICIENTE.** La sección transporta el Q de diseño con lámina "
                       f"yₙ = {y_n:.2f} m ≤ {y_dis:.2f} m (lámina máxima de diseño). "
                       f"Margen de capacidad: {(Qcap_dis - Qd) / Qd * 100:,.0f} %.")
        elif y_n is not None and y_n <= y_fis:
            st.warning(f"⚠️ **SUFICIENTE SOLO SIN BORDE LIBRE.** El flujo pasa "
                       f"(yₙ = {y_n:.2f} m) pero invade el borde libre / margen de llenado "
                       f"(límite de diseño {y_dis:.2f} m, físico {y_fis:.2f} m). "
                       f"No cumple criterio de diseño.")
        else:
            st.error(f"❌ **INSUFICIENTE.** El Q de diseño ({Qd:,.2f} m³/s) supera la capacidad "
                     f"física máxima de la sección ({Qcap_fis:,.2f} m³/s): desborde o "
                     f"presurización. Se requiere ampliar sección, aumentar pendiente o "
                     f"revestimiento más liso.")

        # Verificación contra el límite superior de la banda (si aplica)
        if Qd_sup is not None and estim == "Mediana (central)":
            if Qcap_dis >= Qd_sup:
                st.caption(f"Robustez: la sección también transporta el límite superior de la "
                           f"banda 90 % ({Qd_sup:,.2f} m³/s) dentro de la lámina de diseño.")
            else:
                st.caption(f"⚠️ Robustez: el límite superior de la banda 90 % "
                           f"({Qd_sup:,.2f} m³/s) supera la capacidad de diseño de la sección "
                           f"(utilización {100 * Qd_sup / Qcap_dis:,.0f} %). Decisión sensible a "
                           f"la incertidumbre hidrológica: considerar sección mayor o estudio de detalle.")

        # Advertencias de velocidad y régimen
        if V_n is not None:
            if V_n > v_adm:
                st.warning(f"⚠️ Velocidad {V_n:.2f} m/s > admisible de referencia del "
                           f"revestimiento ({v_adm:.1f} m/s): riesgo de abrasión/erosión. "
                           f"Verificar disipación de energía.")
            if V_n < 0.6:
                st.warning("⚠️ Velocidad < 0.6 m/s: riesgo de sedimentación/colmatación.")
            if Fr_n is not None and 0.9 <= Fr_n <= 1.1:
                st.warning("⚠️ Fr ≈ 1 (régimen crítico): flujo inestable con ondulaciones; "
                           "evitar diseñar en esta zona.")
            elif Fr_n is not None and Fr_n > 1.1:
                st.info("Régimen supercrítico (típico torrencial): verificar aireación, "
                        "sobreelevación en curvas y disipación aguas abajo.")

        # Dibujo de la sección con lámina de agua
        figs = go.Figure()
        if seccion == "Circular":
            D = dims["D"]; R = D / 2
            th = np.linspace(0, 2 * np.pi, 200)
            xs, ys = R * np.cos(th), R + R * np.sin(th)
            figs.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
                                      line=dict(color="#444", width=3), name="Sección"))
            y_w = min(y_n if y_n is not None else y_fis, D * 0.999)
            mask = ys <= y_w
            if mask.sum() > 2:
                xw, yw = xs[mask], ys[mask]
                orden = np.argsort(np.arctan2(yw - R, xw))
                figs.add_trace(go.Scatter(x=np.append(xw[orden], xw[orden][0]),
                                          y=np.append(yw[orden], yw[orden][0]),
                                          fill="toself", fillcolor="rgba(31,119,180,0.45)",
                                          line=dict(width=0), name="Lámina de agua"))
            figs.add_hline(y=y_dis, line_dash="dot", line_color="green",
                           annotation_text=f"Lámina máx. diseño y/D={rel_llenado:.2f} ({y_dis:.2f} m)",
                           annotation_font_size=10)
        else:
            if seccion == "Rectangular":
                b, H = dims["b"], dims["H"]
                xsec = [-b/2, -b/2, b/2, b/2]; ysec = [H, 0, 0, H]
                ancho = lambda yy: b
            elif seccion == "Trapezoidal":
                b, H, z = dims["b"], dims["H"], dims["z"]
                xsec = [-(b/2 + z*H), -b/2, b/2, b/2 + z*H]; ysec = [H, 0, 0, H]
                ancho = lambda yy: b + 2 * z * yy
            else:
                z, H = dims["z"], dims["H"]
                xsec = [-z*H, 0, z*H]; ysec = [H, 0, H]
                ancho = lambda yy: 2 * z * yy
            figs.add_trace(go.Scatter(x=xsec, y=ysec, mode="lines",
                                      line=dict(color="#444", width=3), name="Sección"))
            y_w = min(y_n if y_n is not None else y_fis, dims["H"])
            tw = ancho(y_w)
            if seccion == "Triangular":
                xw = [-tw/2, 0, tw/2]; yw = [y_w, 0, y_w]
            elif seccion == "Rectangular":
                xw = [-tw/2, -tw/2, tw/2, tw/2]; yw = [y_w, 0, 0, y_w]
            else:
                b = dims["b"]
                xw = [-tw/2, -b/2, b/2, tw/2]; yw = [y_w, 0, 0, y_w]
            figs.add_trace(go.Scatter(x=xw + [xw[0]], y=yw + [yw[0]], fill="toself",
                                      fillcolor="rgba(31,119,180,0.45)",
                                      line=dict(width=0), name="Lámina de agua"))
            figs.add_hline(y=y_dis, line_dash="dot", line_color="green",
                           annotation_text=f"Lámina máx. diseño ({y_dis:.2f} m)",
                           annotation_font_size=10)
        figs.update_layout(template="plotly_white", height=380,
                           yaxis=dict(title="y [m]", scaleanchor="x", scaleratio=1),
                           xaxis=dict(title="[m]"),
                           title="Sección transversal y lámina de agua (profundidad normal)",
                           showlegend=True, margin=dict(l=40, r=40, t=60, b=40))
        st.plotly_chart(figs, use_container_width=True)

        st.caption("Supuestos del módulo hidráulico: flujo uniforme y permanente (Manning), sección "
                   "prismática, agua limpia. No modela remanso, flujo gradualmente variado, "
                   "sobreelevación en curvas, transporte de sedimentos ni flujos de detritos; en "
                   "quebradas torrenciales estos efectos reducen la capacidad real — usar el factor "
                   "de obstrucción y verificar con modelación hidráulica de detalle cuando aplique.")

# ============================ TAB LÍMITES ============================
with tab_lim:
    st.markdown("""
**Rango de calibración hidrológica (no extrapolar):** A: 0.01–507 km² · S: 0.4–65 % · CN: 67–99 · Tr base: 100 años.

**Naturaleza del estimador.** Las ecuaciones log-log predicen la **mediana** de Q100; con Duan activado, el valor
esperado. Reportar siempre la banda de predicción 90 %: E1 ×[0.48–2.07] · E2 ×[0.53–1.87] · E3 ×[0.58–1.73].

**Uso del CN (E3).** Exponente con IC bootstrap 90 % [1.8–2.8]: dirección confiable, magnitud no. **No usar E3
para cuantificar escenarios de cambio de uso del suelo** — requiere modelación lluvia-escorrentía.

**Escalamiento por Tr.** Gumbel normalizada con CV explícito (CV = 0.5 provisional; calibrar con series
SIATA/EPM o curvas regionales de crecimiento). Q500 solo como **caudal de verificación**. Se descarta la regla
ln(Tr)/ln(100) por subestimar 20–30 % los caudales de Tr 10–25 años.

**Módulo hidráulico.** Manning en flujo uniforme: válido para tramos prismáticos sin controles de remanso.
La pendiente S₀ es la **local del tramo de la estructura**, no la pendiente media de la cuenca. En sección
circular la capacidad máxima ocurre en y/D ≈ 0.938; por encima el conducto tiende a presurizarse. Las
velocidades admisibles son valores de referencia de la práctica; el diseño definitivo exige verificación de
erosión, disipación y socavación según el estudio de detalle.

**Alcance.** Herramienta de **verificación regional, interventoría y prefactibilidad**. No sustituye estudios
hidrológicos e hidráulicos de detalle para diseño definitivo, ni constituye evaluación de amenaza o riesgo
(Ley 1523 de 2012). **Modelo de trabajo recomendado: E2.**
""")

st.divider()
st.caption("Calibración: base SMA-UORH (600 registros; 571 depurados). Validación: ley de Hack h = 0.527; "
           "estabilidad del exponente sin Hazen-Williams (0.738) y sin promedios metodológicos (0.728).")
