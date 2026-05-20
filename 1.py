import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j1

# === ВВОДНЫЕ ПАРАМЕТРЫ (можно вводить любые значения) ===
lam = 532e-9  # Длина волны света (в метрах)
a = 200e-6  # Полуось эллипса по оси X (в метрах)
b = 100e-6  # Полуось эллипса по оси Y (в метрах)
z = 0.05  # Расстояние до экрана наблюдения (в метрах)
# ========================================================

# --- Физические параметры системы ---
D = max(a, b)  # Характерный размер отверстия
z_fraunhofer = (D ** 2) / lam  # Граница зоны Фраунгофера (теоретическая)
p = (D ** 2) / (lam * z)  # Число Френеля

# Определение режима дифракции
if p < 0.1:
    diff_type = "Дифракция Фраунгофера (дальняя зона)"
    explanation = "Распределение поля на экране эквивалентно преобразованию Фурье апертуры"
    use_numerical_fft = False
elif p < 10.0:
    diff_type = "Дифракция Френеля (ближняя зона, умеренное число зон)"
    explanation = "Наблюдается зонная структура (кольца, интерференционные максимумы/минимумы в центре)"
    use_numerical_fft = True
else:
    diff_type = "Геометрическая оптика / Глубокая ближняя зона"
    explanation = "Картина близка к геометрической тени отверстия с тонкой интерференционной каймой по краям"
    use_numerical_fft = True

# --- Вывод параметров в консоль ---
print("=" * 60)
print("             ПАРАМЕТРЫ ДИФРАКЦИОННОЙ СИСТЕМЫ")
print("=" * 60)
print(f"Длина волны (lambda):          {lam * 1e9:.1f} нм")
print(f"Полуоси апертуры:             a = {a * 1e6:.1f} мкм, b = {b * 1e6:.1f} мкм")
print(f"Расстояние до экрана (z):      {z * 1e3:.1f} мм ({z:.4f} м)")
print(f"Характерный размер (D = max):  {D * 1e6:.1f} мкм")
print(f"Теоретическая граница зоны:    {z_fraunhofer:.4f} м")
print(f"Число Френеля (p):             {p:.4f}")
print(f"Режим дифракции:               {diff_type}")
print(f"Физическое описание:           {explanation}")
print("=" * 60)

# --- РАСЧЕТ ДИФРАКЦИОННОЙ КАРТИНЫ ---

A_ring = 0.61 * lam * z / a
B_ring = 0.61 * lam * z / b

if not use_numerical_fft:
    # --- АНАЛИТИЧЕСКИЙ РАСЧЕТ ДЛЯ ЗОНЫ ФРАУНГОФЕРА ---
    print("Используется аналитическая модель Фраунгофера")
    x_limit = 4 * A_ring
    y_limit = 4 * B_ring

    X = np.linspace(-x_limit, x_limit, 800)
    Y = np.linspace(-y_limit, y_limit, 800)
    XX, YY = np.meshgrid(X, Y)

    w = (2 * np.pi / (lam * z)) * np.sqrt((a * XX) ** 2 + (b * YY) ** 2)

    with np.errstate(divide='ignore', invalid='ignore'):
        intensity = (2 * j1(w) / w) ** 2
        intensity = np.where(w == 0, 1.0, intensity)

    aspect_ratio = y_limit / x_limit
    title_str = f'Дифракция Фраунгофера (Аналитическая модель)\nапертура a/b = {a / b:.2f}, p = {p:.3f}'

else:
    # --- ЧИСЛЕННЫЙ FFT-РАСЧЕТ ДЛЯ ЗОНЫ ФРЕНЕЛЯ ---
    N = 1024

    L_x = max(3 * a, 8 * A_ring)
    L_y = max(3 * b, 8 * B_ring)
    L = max(L_x, L_y)

    dx = L / N
    x = np.arange(-N / 2, N / 2) * dx
    y = np.arange(-N / 2, N / 2) * dx
    XX, YY = np.meshgrid(x, y)

    U_in = np.zeros((N, N), dtype=complex)
    U_in[(XX / a) ** 2 + (YY / b) ** 2 <= 1.0] = 1.0

    z_crit = (L ** 2) / (N * lam)

    if z > z_crit:
        h = (1 / (1j * lam * z)) * np.exp(1j * np.pi / (lam * z) * (XX ** 2 + YY ** 2))
        H = np.fft.fft2(np.fft.fftshift(h)) * (dx ** 2)
        U_out = np.fft.ifft2(np.fft.fft2(U_in) * H)
        method_name = "свертка"
    else:
        freq_x = np.fft.fftfreq(N, d=dx)
        freq_y = np.fft.fftfreq(N, d=dx)
        FX, FY = np.meshgrid(freq_x, freq_y)
        H = np.exp(-1j * np.pi * lam * z * (FX ** 2 + FY ** 2))
        U_out = np.fft.ifft2(np.fft.fft2(U_in) * H)
        method_name = "угловой спектр"

    intensity = np.abs(U_out) ** 2
    if np.max(intensity) > 0:
        intensity = intensity / np.max(intensity)

    x_limit = L / 2
    y_limit = L / 2
    aspect_ratio = 1.0
    title_str = f'Дифракция Френеля (Численный FFT расчет)\nапертура a/b = {a / b:.2f}, p = {p:.2f}'

max_side = 8.0

if aspect_ratio > 1.0:
    fig_height = max_side
    fig_width = max_side / aspect_ratio
else:
    fig_width = max_side
    fig_height = max_side * aspect_ratio

fig_width = max(fig_width, 5.0)
fig_height = max(fig_height, 4.0)

# --- ВИЗУАЛИЗАЦИЯ ---
fig, ax = plt.subplots(figsize=(fig_width + 1.5, fig_height))

gamma = 0.5
img = ax.imshow(
    intensity ** gamma,
    extent=[-x_limit * 1e3, x_limit * 1e3, -y_limit * 1e3, y_limit * 1e3],
    cmap='inferno',
    origin='lower',
    aspect='equal'
)

fig.colorbar(img, ax=ax, label='Относительная интенсивность (с гамма-коррекцией)')
ax.set_xlabel('X (мм)')
ax.set_ylabel('Y (мм)')
ax.set_title(title_str)
ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()