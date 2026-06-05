import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import logging
from backend.controller import SystemController

# Configuración básica de Streamlit
st.set_page_config(
    page_title="S.H.I.E.L.D. Cryptographic Signal Sanitizer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inyección de CSS moderno para una estética visual premium (Glassmorphism & Neon Dark Mode)
st.markdown("""
<style>
    /* Estilos globales y tipografía */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Share+Tech+Mono&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background-color: #0b0c10;
        color: #e1e1e6;
    }
    
    /* Neon Glow Headers */
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(45deg, #00f5ff, #39ff14);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 5px;
    }
    
    .sub-header {
        font-size: 1rem;
        color: #8f9cae;
        margin-bottom: 25px;
        font-family: 'Share Tech Mono', monospace;
    }

    /* Glassmorphism Cards */
    .metric-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(0, 245, 255, 0.15);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 20px 0 rgba(0, 0, 0, 0.3);
        transition: transform 0.3s ease, border 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        border: 1px solid rgba(0, 245, 255, 0.4);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #00f5ff;
        font-family: 'Share Tech Mono', monospace;
        margin-top: 5px;
        text-shadow: 0 0 10px rgba(0, 245, 255, 0.3);
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #8f9cae;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }

    /* Alertas Personalizadas */
    .alert-container-critical {
        background: rgba(239, 68, 68, 0.1);
        border-left: 5px solid #ef4444;
        border-top: 1px solid rgba(239, 68, 68, 0.2);
        border-right: 1px solid rgba(239, 68, 68, 0.2);
        border-bottom: 1px solid rgba(239, 68, 68, 0.2);
        border-radius: 4px;
        padding: 15px;
        margin-bottom: 15px;
    }
    
    .alert-container-warning {
        background: rgba(245, 158, 11, 0.1);
        border-left: 5px solid #f59e0b;
        border-top: 1px solid rgba(245, 158, 11, 0.2);
        border-right: 1px solid rgba(245, 158, 11, 0.2);
        border-bottom: 1px solid rgba(245, 158, 11, 0.2);
        border-radius: 4px;
        padding: 15px;
        margin-bottom: 15px;
    }
    
    .alert-title {
        font-weight: 600;
        font-size: 1.05rem;
        margin-bottom: 5px;
        display: flex;
        justify-content: space-between;
    }
    
    .alert-desc {
        font-size: 0.9rem;
        color: #cbd5e1;
    }
    
    .alert-badge {
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.8rem;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: bold;
    }
    
    .badge-critical {
        background-color: #ef4444;
        color: white;
        box-shadow: 0 0 8px rgba(239, 68, 68, 0.5);
    }
    
    .badge-warning {
        background-color: #f59e0b;
        color: black;
        box-shadow: 0 0 8px rgba(245, 158, 11, 0.5);
    }
    
    /* Configuración Sidebar */
    .css-163gpadd {
        background-color: #0f172a;
    }
</style>
""", unsafe_allow_html=True)

# Instanciar el controlador principal
if 'controller' not in st.session_state:
    st.session_state.controller = SystemController()

controller = st.session_state.controller

# ==========================================
# SIDEBAR - PANEL DE CONTROL
# ==========================================
st.sidebar.markdown("<h2 style='color: #00f5ff; font-family: \"Share Tech Mono\"; margin-top: 0;'>⚙️ PARÁMETROS</h2>", unsafe_allow_html=True)

# 1. Simulación Salsa20
st.sidebar.subheader("1. Simulación Salsa20")
key_str = st.sidebar.text_input("Clave (256-bit / 32 char)", value="institucion_de_salud_key_32_bytes")
nonce_str = st.sidebar.text_input("Nonce (64-bit / 8 char)", value="nonce_08")

# Convertir strings a bytes con validación de longitud
key_bytes = key_str.encode('utf-8')
nonce_bytes = nonce_str.encode('utf-8')

# Asegurar longitudes para simulación
if len(key_bytes) != 32:
    # Ajustar clave a 32 bytes
    key_bytes = key_bytes.ljust(32, b'\x00')[:32]
if len(nonce_bytes) != 8:
    # Ajustar nonce a 8 bytes
    nonce_bytes = nonce_bytes.ljust(8, b'\x00')[:8]

representation = st.sidebar.selectbox("Representación Criptográfica", options=["byte", "bit"], index=0)

# 2. Dimensiones de la Matriz (M x N)
st.sidebar.subheader("2. Estructura de Captura")
rows = st.sidebar.slider("Número de Trazas (M)", min_value=50, max_value=500, value=200, step=10)
cols = st.sidebar.slider("Longitud de Traza (N)", min_value=10, max_value=100, value=50, step=5)

# 3. Simulación de Ruido Físico
st.sidebar.subheader("3. Canal y Ruido Electromagnético")
noise_type = st.sidebar.selectbox("Tipo de Ruido Físico", options=["gaussian", "uniform"], index=0)
snr_db = st.sidebar.slider("Relación Señal/Ruido (SNR dB)", min_value=-10.0, max_value=30.0, value=8.0, step=1.0)

# 4. Ajustes Motor SVD
st.sidebar.subheader("4. Filtrado SVD (Limpieza)")
svd_mode = st.sidebar.selectbox("Estrategia de Umbral", options=["percentage", "components", "hard"], index=0)
if svd_mode == "percentage":
    svd_value = st.sidebar.slider("Porcentaje de Varianza Explicada", min_value=0.50, max_value=0.99, value=0.85, step=0.01)
elif svd_mode == "components":
    svd_value = st.sidebar.slider("Componentes a Conservar (k)", min_value=1, max_value=cols, value=15, step=1)
else:
    svd_value = st.sidebar.slider("Umbral de Valor Singular Mínimo", min_value=0.1, max_value=10.0, value=1.5, step=0.1)

# 5. Análisis de Vulnerabilidades
st.sidebar.subheader("5. Umbrales de Seguridad")
z_threshold = st.sidebar.slider("Umbral de Outliers (Z-score)", min_value=1.5, max_value=5.0, value=3.0, step=0.1)
correlation_threshold = st.sidebar.slider("Umbral de Correlación SCA", min_value=0.10, max_value=0.90, value=0.35, step=0.05)


# ==========================================
# PANTALLA PRINCIPAL
# ==========================================
st.markdown("<h1 class='main-header'>🛡️ S.H.I.E.L.D. Cryptographic Signal Sanitizer</h1>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>SVD/PCA Hybrid Matrix Denoiser & Lateral-Channel Leakage Diagnostic Engine</div>", unsafe_allow_html=True)

# Ejecutar el pipeline principal con los parámetros elegidos
try:
    results, elapsed_time = controller.run_pipeline(
        key=key_bytes,
        nonce=nonce_bytes,
        rows=rows,
        cols=cols,
        representation=representation,
        snr_db=snr_db,
        noise_type=noise_type,
        svd_mode=svd_mode,
        svd_value=svd_value,
        pca_components=3,
        z_threshold=z_threshold,
        correlation_threshold=correlation_threshold
    )
except Exception as e:
    st.error(f"Error en la ejecución del backend: {e}")
    st.stop()

# Calcular métricas básicas
n_alerts = len(results["alerts"])
n_outliers = np.sum(np.abs(results["z_scores"]) >= z_threshold)
n_normal = rows - n_outliers

# Mostrar panel de control rápido / Tarjetas de Métricas
col1, col2, col3, col4 = st.columns(4)

with col1:
    # Validar que no se exceda el tiempo límite
    time_color = "#39ff14" if elapsed_time < 3.0 else "#ef4444"
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Tiempo de Cómputo</div>
        <div class='metric-value' style='color: {time_color};'>{elapsed_time*1000:.2f} ms</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Rango SVD Retenido (k)</div>
        <div class='metric-value'>{results["k_retained"]} / {len(results["svd_spectrum"])}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    alert_color = "#ef4444" if n_alerts > 0 else "#39ff14"
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Alertas Activas</div>
        <div class='metric-value' style='color: {alert_color};'>{n_alerts}</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    outlier_color = "#ef4444" if n_outliers > 0 else "#39ff14"
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Anomalías (Integridad)</div>
        <div class='metric-value' style='color: {outlier_color};'>{n_outliers}</div>
    </div>
    """, unsafe_allow_html=True)

st.write("") # Espaciador

# Configurar pestañas
tab1, tab2, tab3 = st.tabs([
    "🌐 Nube de Puntos 3D (WebGL / Three.js)",
    "📊 Diagnóstico 2D y Espectro Matemático",
    "⚠️ Alertas e Informe de Vulnerabilidades"
])

# ==========================================
# PESTAÑA 1: VISUALIZADOR 3D (WebGL / Three.js)
# ==========================================
with tab1:
    st.subheader("Análisis de Clústeres Tridimensionales de Señal Criptográfica")
    st.write("Cada punto en el espacio 3D representa la firma de un ciclo de cifrado proyectado sobre los componentes principales del PCA tras remover el ruido con SVD.")

    # Preparar datos para ser consumidos por Three.js en formato JSON
    pca_data = results["pca_projected"]
    z_scores = results["z_scores"]
    
    three_data = []
    for idx in range(len(pca_data)):
        three_data.append({
            "x": float(pca_data[idx, 0]),
            "y": float(pca_data[idx, 1]),
            "z": float(pca_data[idx, 2]),
            "is_outlier": bool(abs(z_scores[idx]) >= z_threshold)
        })
    
    three_data_json = json.dumps(three_data)

    # Código HTML/JS embebido con Three.js
    three_js_html = f"""
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <style>
            body {{ margin: 0; overflow: hidden; background-color: #0b0c10; font-family: 'Inter', sans-serif; }}
            #canvas-container {{ width: 100vw; height: 100vh; position: absolute; top: 0; left: 0; }}
            #legend {{
                position: absolute;
                bottom: 20px;
                left: 20px;
                background: rgba(15, 23, 42, 0.9);
                border: 1px solid rgba(0, 245, 255, 0.25);
                border-radius: 8px;
                padding: 14px;
                color: #ffffff;
                font-size: 12px;
                backdrop-filter: blur(8px);
                z-index: 10;
            }}
            .legend-item {{ display: flex; align-items: center; margin-bottom: 8px; }}
            .legend-color {{ width: 12px; height: 12px; border-radius: 50%; margin-right: 8px; }}
            .legend-color.normal {{ background-color: #39ff14; box-shadow: 0 0 10px #39ff14; }}
            .legend-color.outlier {{ background-color: #ff3333; box-shadow: 0 0 10px #ff3333; }}
            #info {{
                position: absolute;
                top: 20px;
                left: 20px;
                color: rgba(0, 245, 255, 0.85);
                font-family: monospace;
                font-size: 11px;
                background: rgba(15, 23, 42, 0.75);
                border: 1px solid rgba(0, 245, 255, 0.1);
                padding: 8px 14px;
                border-radius: 4px;
                pointer-events: none;
            }}
        </style>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
    </head>
    <body>
        <div id="info">BOTÓN IZQ: Rotar | SCROLL: Zoom | BOTÓN DER: Desplazar</div>
        <div id="legend">
            <div class="legend-item">
                <div class="legend-color normal"></div>
                <span>Firma Criptográfica Segura ({n_normal} puntos)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color outlier"></div>
                <span>Anomalía / Alteración Detectada ({n_outliers} puntos)</span>
            </div>
        </div>
        <div id="canvas-container"></div>

        <script>
            const pointsData = {three_data_json};
            
            const container = document.getElementById('canvas-container');
            const scene = new THREE.Scene();
            
            // Neblina para dar profundidad
            scene.fog = new THREE.FogExp2(0x0b0c10, 0.02);

            const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 1000);
            camera.position.set(10, 8, 12);

            const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: false }});
            renderer.setSize(window.innerWidth, window.innerHeight);
            renderer.setPixelRatio(window.devicePixelRatio);
            renderer.setClearColor(0x0b0c10, 1);
            container.appendChild(renderer.domElement);

            const controls = new THREE.OrbitControls(camera, renderer.domElement);
            controls.enableDamping = true;
            controls.dampingFactor = 0.05;
            controls.maxDistance = 60;
            controls.minDistance = 2;

            // Rejilla de fondo
            const gridHelper = new THREE.GridHelper(30, 30, 0x00f5ff, 0x1f2430);
            gridHelper.position.y = -6;
            scene.add(gridHelper);

            // Ejes de referencia tridimensional
            const axesHelper = new THREE.AxesHelper(6);
            scene.add(axesHelper);

            // Luces
            const ambientLight = new THREE.AmbientLight(0xffffff, 0.35);
            scene.add(ambientLight);
            
            const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
            dirLight.position.set(15, 25, 15);
            scene.add(dirLight);

            // Creación de puntos
            const geometry = new THREE.BufferGeometry();
            const positions = [];
            const colors = [];

            // Escalar posiciones
            let maxVal = 1;
            pointsData.forEach(p => {{
                const dist = Math.sqrt(p.x*p.x + p.y*p.y + p.z*p.z);
                if (dist > maxVal) maxVal = dist;
            }});
            const scale = 10 / maxVal;

            pointsData.forEach(p => {{
                positions.push(p.x * scale, p.y * scale, p.z * scale);
                if (p.is_outlier) {{
                    // Rojo brillante para anomalías
                    colors.push(1.0, 0.1, 0.1);
                }} else {{
                    // Cyan brillante para datos seguros
                    colors.push(0.0, 0.96, 1.0);
                }}
            }});

            geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
            geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));

            // Textura circular con difuminado para los puntos
            const canvas = document.createElement('canvas');
            canvas.width = 32;
            canvas.height = 32;
            const ctx = canvas.getContext('2d');
            const grad = ctx.createRadialGradient(16, 16, 0, 16, 16, 16);
            grad.addColorStop(0, 'rgba(255,255,255,1)');
            grad.addColorStop(0.3, 'rgba(255,255,255,0.8)');
            grad.addColorStop(1, 'rgba(255,255,255,0)');
            ctx.fillStyle = grad;
            ctx.fillRect(0, 0, 32, 32);
            const texture = new THREE.CanvasTexture(canvas);

            const material = new THREE.PointsMaterial({{
                size: 0.65,
                vertexColors: true,
                map: texture,
                transparent: true,
                alphaTest: 0.01,
                depthWrite: false,
                blending: THREE.AdditiveBlending
            }});

            const points = new THREE.Points(geometry, material);
            scene.add(points);

            // Centrar cámara en la nube de puntos
            const box = new THREE.Box3().setFromObject(points);
            const center = new THREE.Vector3();
            box.getCenter(center);
            controls.target.copy(center);

            // Animación y Render
            function animate() {{
                requestAnimationFrame(animate);
                
                // Rotación pasiva muy sutil
                points.rotation.y += 0.001;
                
                controls.update();
                renderer.render(scene, camera);
            }}
            animate();

            // Auto-redimensionado
            window.addEventListener('resize', onWindowResize, false);
            function onWindowResize() {{
                camera.aspect = window.innerWidth / window.innerHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(window.innerWidth, window.innerHeight);
            }}
        </script>
    </body>
    </html>
    """
    
    st.components.v1.html(three_js_html, height=600)

# ==========================================
# PESTAÑA 2: DIAGNÓSTICO 2D Y MÉTRICAS
# ==========================================
with tab2:
    st.subheader("Análisis de Varianza, Valores Singulares y Fuga Criptográfica")
    
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.markdown("<h4 style='color: #00f5ff;'>Espectro de Valores Singulares (SVD)</h4>", unsafe_allow_html=True)
        st.write("Gráfico Scree que muestra el decaimiento de la energía. Los valores eliminados corresponden a la derecha de la línea roja.")
        
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor('#0f172a')
        ax.set_facecolor('#0f172a')
        
        spectrum = results["svd_spectrum"]
        k = results["k_retained"]
        
        ax.plot(range(1, len(spectrum) + 1), spectrum, 'o-', color='#00f5ff', linewidth=2, label="Valores Singulares")
        ax.axvline(x=k, color='#ef4444', linestyle='--', linewidth=2, label=f"Corte SVD (k={k})")
        ax.fill_between(range(1, k + 1), 0, spectrum[:k], color='#00f5ff', alpha=0.15, label="Señal Retenida")
        ax.fill_between(range(k, len(spectrum) + 1), 0, spectrum[k-1:], color='#ef4444', alpha=0.1, label="Ruido Removido")
        
        ax.set_xlabel("Índice de Valor Singular", color='#8f9cae', fontsize=10)
        ax.set_ylabel("Valor Singular (Amplitud)", color='#8f9cae', fontsize=10)
        ax.tick_params(colors='#8f9cae')
        ax.spines['bottom'].set_color('#334155')
        ax.spines['top'].set_color('#334155')
        ax.spines['left'].set_color('#334155')
        ax.spines['right'].set_color('#334155')
        ax.legend(facecolor='#0f172a', edgecolor='#334155', labelcolor='#e1e1e6')
        ax.grid(True, color='#1e293b', linestyle=':', alpha=0.5)
        
        st.pyplot(fig)
        
    with col_chart2:
        st.markdown("<h4 style='color: #00f5ff;'>Correlación de Canal Lateral (CEMA)</h4>", unsafe_allow_html=True)
        st.write("Fugas electromagnéticas en el tiempo. Puntos por encima del umbral representan muestras vulnerables a ataques físicos.")
        
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor('#0f172a')
        ax.set_facecolor('#0f172a')
        
        correlations = results["correlations"]
        
        ax.plot(range(len(correlations)), np.abs(correlations), color='#39ff14', linewidth=2, label="|r| Correlación")
        ax.axhline(y=correlation_threshold, color='#ef4444', linestyle=':', linewidth=2, label=f"Umbral de Alerta ({correlation_threshold})")
        
        # Resaltar puntos vulnerables
        leak_indices = np.where(np.abs(correlations) >= correlation_threshold)[0]
        if len(leak_indices) > 0:
            ax.scatter(leak_indices, np.abs(correlations)[leak_indices], color='#ef4444', s=60, zorder=5, label="Fugas Detectadas")
            
        ax.set_xlabel("Muestra Temporal (Instante)", color='#8f9cae', fontsize=10)
        ax.set_ylabel("Valor Absoluto de Pearson |r|", color='#8f9cae', fontsize=10)
        ax.tick_params(colors='#8f9cae')
        ax.spines['bottom'].set_color('#334155')
        ax.spines['top'].set_color('#334155')
        ax.spines['left'].set_color('#334155')
        ax.spines['right'].set_color('#334155')
        ax.legend(facecolor='#0f172a', edgecolor='#334155', labelcolor='#e1e1e6')
        ax.grid(True, color='#1e293b', linestyle=':', alpha=0.5)
        
        st.pyplot(fig)

    # Gráfico de Varianza Explicada Acumulada del PCA
    st.write("")
    st.markdown("<h4 style='color: #00f5ff;'>Varianza Explicada Acumulada por Componentes PCA</h4>", unsafe_allow_html=True)
    
    variance_ratio = results["pca_variance_ratio"]
    cum_var = np.cumsum(variance_ratio) * 100
    
    fig2, ax2 = plt.subplots(figsize=(12, 3.2))
    fig2.patch.set_facecolor('#0f172a')
    ax2.set_facecolor('#0f172a')
    
    bars = ax2.bar(range(1, len(variance_ratio) + 1), variance_ratio * 100, color='#1e293b', edgecolor='#00f5ff', width=0.4, label='Varianza por Componente')
    ax2.plot(range(1, len(cum_var) + 1), cum_var, 's-', color='#39ff14', linewidth=2, label='Varianza Acumulada')
    
    for bar in bars:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.1f}%", ha='center', va='bottom', color='#e1e1e6', fontsize=9)
        
    ax2.set_xlabel("Componente Principal (PC)", color='#8f9cae', fontsize=10)
    ax2.set_ylabel("% Varianza Explicada", color='#8f9cae', fontsize=10)
    ax2.set_xticks(range(1, len(variance_ratio) + 1))
    ax2.set_xticklabels([f"PC{i}" for i in range(1, len(variance_ratio) + 1)])
    ax2.tick_params(colors='#8f9cae')
    ax2.spines['bottom'].set_color('#334155')
    ax2.spines['top'].set_color('#334155')
    ax2.spines['left'].set_color('#334155')
    ax2.spines['right'].set_color('#334155')
    ax2.legend(facecolor='#0f172a', edgecolor='#334155', labelcolor='#e1e1e6', loc="center right")
    ax2.grid(True, color='#1e293b', linestyle=':', alpha=0.5)
    
    st.pyplot(fig2)

# ==========================================
# PESTAÑA 3: ALERTAS E INFORME DE VULNERABILIDADES
# ==========================================
with tab3:
    st.subheader("Informe de Seguridad Diagnóstica y Diagnóstico de Fugas")
    st.write("A continuación se enumeran las vulnerabilidades y fallos físicos detectados mediante análisis estadístico avanzado sobre el lote de datos capturado.")

    alerts = results["alerts"]

    if len(alerts) == 0:
        st.success("🔒 SISTEMA DE CLAVES INTEGRAS: No se detectaron anomalías físicas de hardware ni puntos de fuga electromagnética en este lote.")
    else:
        for alert in alerts:
            severity = alert.get("severity", "WARNING")
            badge_class = "badge-critical" if severity == "CRITICAL" else "badge-warning"
            container_style = "alert-container-critical" if severity == "CRITICAL" else "alert-container-warning"
            
            st.markdown(f"""
            <div class='{container_style}'>
                <div class='alert-title'>
                    <span>🛡️ {alert["type"]} en {alert["component"]}</span>
                    <span class='alert-badge {badge_class}'>{severity}</span>
                </div>
                <div style='color: #00f5ff; font-weight: 600; margin-bottom: 5px; font-size: 0.95rem;'>{alert["metric"]}</div>
                <div class='alert-desc'>{alert["description"]}</div>
            </div>
            """, unsafe_allow_html=True)
            
    # Mostrar tabla detallada con los Z-scores de outliers
    st.write("")
    st.markdown("<h4 style='color: #00f5ff;'>Diagnóstico Completo por Muestra</h4>", unsafe_allow_html=True)
    
    df_diag = pd.DataFrame({
        "ID Muestra": range(rows),
        "Z-Score de Anomalía": results["z_scores"],
        "Estado": ["ANÓMALO (CRITICAL)" if abs(z) >= z_threshold else "Normal (Seguro)" for z in results["z_scores"]]
    })
    
    # Filtrar solo anómalos o sospechosos para no saturar al usuario
    df_anomalos = df_diag[df_diag["Estado"] != "Normal (Seguro)"]
    if len(df_anomalos) > 0:
        st.write("Detalle de muestras de datos sospechosas de inyección de fallos:")
        st.dataframe(df_anomalos.style.format({"Z-Score de Anomalía": "{:.4f}"}), use_container_width=True)
    else:
        st.write("Todas las muestras individuales del lote se encuentran dentro de límites normales de varianza residual.")
