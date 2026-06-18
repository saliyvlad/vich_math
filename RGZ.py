import math

# Исходное ДУ 2-го порядка: y'' = (e^x + y) / 2
# Начальные условия: y(0) = 1, y'(0) = 2

def f(x, y, z):
    """Правая часть уравнения y'' = f(x, y, z)"""
    return (math.exp(x) + y) / 2

def exact_solution(x):
    """Точное решение: y = sqrt(2)*sinh(x/sqrt(2)) + e^x"""
    return math.sqrt(2) * math.sinh(x / math.sqrt(2)) + math.exp(x)

def runge_kutta_2_step(x, y, z, h):
    """Один шаг метода Рунге-Кутта 2-го порядка (Хойн)"""
    k1_y = z
    k1_z = f(x, y, z)
    
    k2_y = z + h * k1_z
    k2_z = f(x + h, y + h * k1_y, z + h * k1_z)
    
    y_new = y + h/2 * (k1_y + k2_y)
    z_new = z + h/2 * (k1_z + k2_z)
    x_new = x + h
    
    return x_new, y_new, z_new

def runge_kutta_2_midpoint_step(x, y, z, h):
    """Один шаг метода Рунге-Кутта 2-го порядка (средняя точка)"""
    k1_y = z
    k1_z = f(x, y, z)
    
    k2_y = z + h/2 * k1_z
    k2_z = f(x + h/2, y + h/2 * k1_y, z + h/2 * k1_z)
    
    y_new = y + h * k2_y
    z_new = z + h * k2_z
    x_new = x + h
    
    return x_new, y_new, z_new

def runge_kutta_4_step(x, y, z, h):
    """Один шаг метода Рунге-Кутта 4-го порядка"""
    k1_y = z
    k1_z = f(x, y, z)
    
    k2_y = z + h/2 * k1_z
    k2_z = f(x + h/2, y + h/2 * k1_y, z + h/2 * k1_z)
    
    k3_y = z + h/2 * k2_z
    k3_z = f(x + h/2, y + h/2 * k2_y, z + h/2 * k2_z)
    
    k4_y = z + h * k3_z
    k4_z = f(x + h, y + h * k3_y, z + h * k3_z)
    
    y_new = y + h/6 * (k1_y + 2*k2_y + 2*k3_y + k4_y)
    z_new = z + h/6 * (k1_z + 2*k2_z + 2*k3_z + k4_z)
    x_new = x + h
    
    return x_new, y_new, z_new

def solve_to_end(x0, y0, z0, x_end, h, method_func):
    """Решение ДУ до конечной точки, возврат (y, z, n_steps)"""
    n_steps = int(round((x_end - x0) / h))
    x, y, z = x0, y0, z0
    for _ in range(n_steps):
        x, y, z = method_func(x, y, z, h)
    return y, z, n_steps

def find_step_for_accuracy(x0, y0, z0, x_end, target_accuracy, method_func, method_name, order):
    """Подбор шага h методом дробления для достижения заданной точности"""
    h = 0.1
    max_iterations = 25
    y_exact = exact_solution(x_end)
    
    for iteration in range(1, max_iterations + 1):
        # Решение с шагом h
        y_h, _, _ = solve_to_end(x0, y0, z0, x_end, h, method_func)
        # Решение с шагом h/2
        y_h2, _, _ = solve_to_end(x0, y0, z0, x_end, h/2, method_func)
        
        # Оценка погрешности по правилу Рунге
        coefficient = 2**order - 1
        error_estimate = abs(y_h2 - y_h) / coefficient
        actual_error = abs(y_h - y_exact)
        
        if error_estimate < target_accuracy:
            return h, iteration, y_h, actual_error
        
        h = h / 2
    
    return h, max_iterations, y_h, actual_error

def print_accuracy_table():
    """Вывод таблицы с подбором шага для различных точностей"""
    x0 = 0.0
    y0 = 1.0
    z0 = 2.0
    x_end = 1.0
    
    accuracies = [1e-4, 1e-6, 1e-8]
    
    methods = [
        (runge_kutta_4_step, "RK4", 4),
        (runge_kutta_2_midpoint_step, "RK2 (средняя точка)", 2)
    ]
    
    print()
    print(" " * 50 + "--- ЗАДАЧА КОШИ ---")
    print(f"{'Точность':<12} | {'Метод':<22} | {'Шаг h':<12} | {'Итер.':<7} | {'y(1.0) числ.':<16} | {'Погрешность':<12}")
    print("-" * 100)
    
    for accuracy in accuracies:
        for method_func, method_name, order in methods:
            h, iters, y_num, error = find_step_for_accuracy(
                x0, y0, z0, x_end, accuracy, method_func, method_name, order
            )
            print(f"{accuracy:<12.0e} | {method_name:<22} | {h:<12.6f} | {iters:<7} | {y_num:<16.10f} | {error:<12.2e}")
    
    print("-" * 100)
    print()

def solve_ode_double_calculation(x0, y0, z0, x_end, h, method_func, method_name, order):
    """
    Решение ДУ методом двойного пересчета
    (с оценкой погрешности по правилу Рунге)
    """
    # Первый расчет с шагом h
    n_steps = int((x_end - x0) / h)
    x = x0
    y = y0
    z = z0
    
    print(f"\n{method_name} (порядок {order}):")
    print(f"{'x':>8} {'y (h)':>12} {'y (h/2)':>12} {'y точное':>12} {'Погрешность':>12}")
    print("-" * 70)
    
    results_h = [(x, y, z)]
    
    for i in range(n_steps):
        x, y, z = method_func(x, y, z, h)
        results_h.append((x, y, z))
    
    # Второй расчет с шагом h/2
    h2 = h / 2
    n_steps2 = int((x_end - x0) / h2)
    x = x0
    y = y0
    z = z0
    
    results_h2 = [(x, y, z)]
    
    for i in range(n_steps2):
        x, y, z = method_func(x, y, z, h2)
        results_h2.append((x, y, z))
    
    # Сравнение результатов
    for i in range(len(results_h)):
        x_h, y_h, z_h = results_h[i]
        
        # Находим соответствующую точку во втором расчете
        idx = i * 2  # так как шаг в 2 раза меньше
        if idx < len(results_h2):
            x_h2, y_h2, z_h2 = results_h2[idx]
            
            # Точное решение
            y_exact = exact_solution(x_h)
            
            # Оценка погрешности по правилу Рунге
            coefficient = 2**order - 1
            error_estimate = abs(y_h2 - y_h) / coefficient
            
            print(f"{x_h:8.4f} {y_h:12.6f} {y_h2:12.6f} {y_exact:12.6f} {error_estimate:12.6e}")
    
    return results_h, results_h2

# ==================== ОСНОВНАЯ ПРОГРАММА ====================
if __name__ == "__main__":
    # Параметры
    x0 = 0.0        # начальная точка
    y0 = 1.0        # y(0) = 1
    z0 = 2.0        # y'(0) = 2
    x_end = 1.0     # конечная точка
    
    # Сначала выводим таблицу с точностями
    print_accuracy_table()
    
    # Точности для вывода
    epsilons = [1e-4, 1e-8]
    
    # Методы
    methods = [
        (runge_kutta_2_step, "Метод Рунге-Кутта 2-го порядка", 2),
        (runge_kutta_4_step, "Метод Рунге-Кутта 4-го порядка", 4)
    ]
    
    print("=" * 70)
    print("РЕШЕНИЕ ДУ 2-го ПОРЯДКА МЕТОДОМ ДВОЙНОГО ПЕРЕСЧЕТА")
    print("Уравнение: y'' = (e^x + y) / 2")
    print("Начальные условия: y(0) = 1, y'(0) = 2")
    # print("Точное решение: y = sqrt(2)*sinh(x/sqrt(2)) + e^x")
    print(f"y(1.0) точное = {exact_solution(1.0):.10f}")
    print("=" * 70)
    
    # Для каждой точности
    for eps in epsilons:
        print(f"\n{'=' * 70}")
        print(f"ТОЧНОСТЬ: eps = {eps:.0e}")
        print(f"{'=' * 70}")
        
        # Для каждой точности используем разные начальные шаги
        h_values = {
            1e-4: 0.1,   # для 10^-4
            1e-8: 0.01   # для 10^-8
        }
        
        h = h_values[eps]
        
        # Для каждого метода
        for method_func, method_name, order in methods:
            print(f"\n{'-' * 70}")
            print(f"Метод: {method_name}")
            print(f"Начальный шаг h = {h}")
            print(f"{'-' * 70}")
            
            results_h, results_h2 = solve_ode_double_calculation(
                x0, y0, z0, x_end, h, method_func, method_name, order
            )
    
    print("\n" + "=" * 70)
    print("ВЫВОД ЗАВЕРШЕН")
    print("=" * 70)