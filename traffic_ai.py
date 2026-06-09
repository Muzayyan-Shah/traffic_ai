import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.widgets import Button
import numpy as np
import heapq
import random
from collections import deque
import time
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyBboxPatch

# ==================== SEARCH ALGORITHMS ====================

def manhattan_heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def get_neighbors(node, grid_size, traffic_data):
    r, c = node
    neighbors = []
    for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < grid_size and 0 <= nc < grid_size:
            edge_key = (node, (nr, nc))
            if traffic_data.get(edge_key, 1.0) < 15:
                neighbors.append((nr, nc))
    return neighbors

def get_edge_cost(node1, node2, traffic_data):
    key = (node1, node2)
    reverse = (node2, node1)
    return traffic_data.get(key, traffic_data.get(reverse, 1.0))

def bfs_search(start, goal, grid_size, traffic_data):
    queue = deque([(start, [start])])
    visited = {start}
    nodes_explored = 0
    while queue:
        node, path = queue.popleft()
        nodes_explored += 1
        if node == goal:
            return path, nodes_explored
        for neighbor in get_neighbors(node, grid_size, traffic_data):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
    return None, nodes_explored

def dfs_search(start, goal, grid_size, traffic_data):
    stack = [(start, [start])]
    visited = {start}
    nodes_explored = 0
    while stack:
        node, path = stack.pop()
        nodes_explored += 1
        if node == goal:
            return path, nodes_explored
        for neighbor in get_neighbors(node, grid_size, traffic_data):
            if neighbor not in visited:
                visited.add(neighbor)
                stack.append((neighbor, path + [neighbor]))
    return None, nodes_explored

def ucs_search(start, goal, grid_size, traffic_data):
    pq = [(0, start, [start])]
    visited = {}
    nodes_explored = 0
    while pq:
        cost, node, path = heapq.heappop(pq)
        nodes_explored += 1
        if node in visited and visited[node] <= cost:
            continue
        visited[node] = cost
        if node == goal:
            return path, nodes_explored
        for neighbor in get_neighbors(node, grid_size, traffic_data):
            new_cost = cost + get_edge_cost(node, neighbor, traffic_data)
            heapq.heappush(pq, (new_cost, neighbor, path + [neighbor]))
    return None, nodes_explored

def astar_search(start, goal, grid_size, traffic_data):
    pq = [(manhattan_heuristic(start, goal), 0, start, [start])]
    visited = {}
    nodes_explored = 0
    while pq:
        f_score, g_score, node, path = heapq.heappop(pq)
        nodes_explored += 1
        if node in visited and visited[node] <= g_score:
            continue
        visited[node] = g_score
        if node == goal:
            return path, nodes_explored
        for neighbor in get_neighbors(node, grid_size, traffic_data):
            new_g = g_score + get_edge_cost(node, neighbor, traffic_data)
            new_f = new_g + manhattan_heuristic(neighbor, goal)
            heapq.heappush(pq, (new_f, new_g, neighbor, path + [neighbor]))
    return None, nodes_explored

def path_cost(path, traffic_data):
    if not path:
        return float('inf')
    total = 0
    for i in range(len(path)-1):
        total += get_edge_cost(path[i], path[i+1], traffic_data)
    return total

def hill_climbing_route(start, goal, grid_size, traffic_data):
    initial_path, _ = astar_search(start, goal, grid_size, traffic_data)
    if not initial_path:
        return None, 0
    
    current = initial_path[:]
    current_cost = path_cost(current, traffic_data)
    iterations = 0
    
    for _ in range(50):
        iterations += 1
        improved = False
        for i in range(1, len(current)-1):
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                r, c = current[i]
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    alt_path = current[:i] + [(nr, nc)] + current[i+1:]
                    if alt_path[-1] == goal and (nr, nc) not in alt_path[i+1:]:
                        alt_cost = path_cost(alt_path, traffic_data)
                        if alt_cost < current_cost:
                            current = alt_path
                            current_cost = alt_cost
                            improved = True
                            break
            if improved:
                break
        if not improved:
            break
    
    return current, iterations

# ==================== TRAFFIC GENERATOR ====================

def generate_traffic(grid_size, pattern="clear", severity=5):
    traffic = {}
    
    for r in range(grid_size):
        for c in range(grid_size):
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    key = ((r,c), (nr,nc))
                    if key in traffic:
                        continue
                    
                    if pattern == "clear":
                        traffic[key] = 1.0
                    
                    elif pattern == "random_jam":
                        traffic[key] = 1.0 + random.random() * severity if random.random() < 0.25 else 1.0
                    
                    elif pattern == "rush_hour":
                        mid = grid_size // 2
                        dist = abs(r - mid) + abs(c - mid)
                        traffic[key] = 2.0 + (severity * 0.5) if dist <= 2 else 1.0
                    
                    elif pattern == "construction":
                        if (r == grid_size//2 and c == grid_size//2) or (nr == grid_size//2 and nc == grid_size//2):
                            traffic[key] = 8.0
                        else:
                            traffic[key] = 1.0
                    
                    elif pattern == "accident":
                        accident_zone = {(grid_size//2-1, grid_size//2), (grid_size//2, grid_size//2), (grid_size//2, grid_size//2-1)}
                        if ((r,c) in accident_zone or (nr,nc) in accident_zone) and abs(r-nr) + abs(c-nc) == 1:
                            traffic[key] = 12.0
                        else:
                            traffic[key] = 1.0
                    
                    elif pattern == "spiral":
                        traffic[key] = 3.0 if max(abs(r-grid_size//2), abs(c-grid_size//2)) <= 1 else 1.0
    
    return traffic

# ==================== SIMULATION CLASS ====================

class AmbulanceSimulator:
    def __init__(self, grid_size=8):
        self.grid_size = grid_size
        self.start = (0, 0)
        self.goal = (grid_size-1, grid_size-1)
        self.traffic_data = generate_traffic(grid_size, "clear")
        self.current_path = None
        self.current_algorithm = "astar"
        self.visited_edges = []
        self.ambulance_pos = self.start
        self.is_moving = False
        self.animation = None
        self.step_index = 0
        self.nodes_explored = 0
        self.search_time = 0
        self.current_traffic_pattern = "clear"
        
        # Setup figure
        self.fig = plt.figure(figsize=(16, 10), facecolor='#0a0e1a')
        self.fig.suptitle('🚑 AMBULANCE AI - SMART CITY TRAFFIC NAVIGATION SYSTEM', 
                         fontsize=16, fontweight='bold', color='#00e5ff', y=0.98)
        
        # Main grid axis
        self.ax_grid = self.fig.add_subplot(111)
        self.ax_grid.set_position([0.03, 0.05, 0.52, 0.88])
        
        # Create buttons
        self.create_buttons()
        
        # Status bar
        self.status_ax = self.fig.add_axes([0.03, 0.94, 0.52, 0.03])
        self.status_ax.axis('off')
        self.status_text = self.status_ax.text(0.5, 0.5, '✅ SYSTEM READY - Click FIND PATH to start', 
                                               ha='center', va='center', 
                                               fontsize=10, fontweight='bold',
                                               color='#00ff88',
                                               bbox=dict(boxstyle='round', facecolor='#0f1628', alpha=0.9))
        
        # Initial path find
        self.find_optimal_path()
        self.visualize()
    
    def create_buttons(self):
        """Create all buttons with proper callbacks"""
        
        # Algorithm section header
        algo_header = self.fig.add_axes([0.58, 0.90, 0.39, 0.05])
        algo_header.axis('off')
        algo_header.text(0.5, 0.5, '🔍 SEARCH ALGORITHMS', fontsize=12, 
                        fontweight='bold', color='#00e5ff', ha='center')
        
        # Algorithm buttons
        self.alg_bfs = self.add_button('BFS', 0.58, 0.82, '#2196F3', lambda x: self.change_algorithm('bfs'))
        self.alg_dfs = self.add_button('DFS', 0.72, 0.82, '#9C27B0', lambda x: self.change_algorithm('dfs'))
        self.alg_ucs = self.add_button('UCS', 0.86, 0.82, '#FF9800', lambda x: self.change_algorithm('ucs'))
        self.alg_astar = self.add_button('A*', 0.65, 0.74, '#4CAF50', lambda x: self.change_algorithm('astar'))
        self.alg_hill = self.add_button('Hill Climb', 0.79, 0.74, '#FF5722', lambda x: self.change_algorithm('hill_climb'))
        
        # Traffic section header
        traffic_header = self.fig.add_axes([0.58, 0.65, 0.39, 0.05])
        traffic_header.axis('off')
        traffic_header.text(0.5, 0.5, '🚦 TRAFFIC SCENARIOS', fontsize=12, 
                          fontweight='bold', color='#ffd600', ha='center')
        
        # Traffic buttons
        self.traffic_clear = self.add_button('🌿 CLEAR', 0.58, 0.57, '#00ff88', lambda x: self.set_traffic('clear'))
        self.traffic_random = self.add_button('🎲 RANDOM', 0.72, 0.57, '#FF9800', lambda x: self.set_traffic('random_jam'))
        self.traffic_rush = self.add_button('🕐 RUSH HR', 0.86, 0.57, '#FF5722', lambda x: self.set_traffic('rush_hour'))
        self.traffic_const = self.add_button('🚧 CONST', 0.58, 0.49, '#9C27B0', lambda x: self.set_traffic('construction'))
        self.traffic_accid = self.add_button('💥 ACCID', 0.72, 0.49, '#f44336', lambda x: self.set_traffic('accident'))
        self.traffic_spiral = self.add_button('🌀 SPIRAL', 0.86, 0.49, '#2196F3', lambda x: self.set_traffic('spiral'))
        
        # Control section header
        control_header = self.fig.add_axes([0.58, 0.40, 0.39, 0.05])
        control_header.axis('off')
        control_header.text(0.5, 0.5, '🎮 CONTROLS', fontsize=12, 
                          fontweight='bold', color='#00ff88', ha='center')
        
        # Control buttons
        ax_find = self.fig.add_axes([0.58, 0.32, 0.18, 0.07])
        self.btn_find = Button(ax_find, '🎯 FIND PATH', color='#00ff88', hovercolor='#00cc66')
        self.btn_find.label.set_color('black')
        self.btn_find.label.set_fontweight('bold')
        self.btn_find.label.set_fontsize(11)
        self.btn_find.on_clicked(lambda x: self.find_optimal_path())
        
        ax_sim = self.fig.add_axes([0.79, 0.32, 0.18, 0.07])
        self.btn_sim = Button(ax_sim, '🚑 SIMULATE', color='#ff3d57', hovercolor='#cc3045')
        self.btn_sim.label.set_color('white')
        self.btn_sim.label.set_fontweight('bold')
        self.btn_sim.label.set_fontsize(11)
        self.btn_sim.on_clicked(lambda x: self.start_simulation())
        
        ax_stop = self.fig.add_axes([0.58, 0.23, 0.18, 0.07])
        self.btn_stop = Button(ax_stop, '⏹️ STOP', color='#ffd600', hovercolor='#ffaa00')
        self.btn_stop.label.set_color('black')
        self.btn_stop.label.set_fontweight('bold')
        self.btn_stop.on_clicked(lambda x: self.stop_simulation())
        
        ax_reset = self.fig.add_axes([0.79, 0.23, 0.18, 0.07])
        self.btn_reset = Button(ax_reset, '🔄 RESET', color='#7c4dff', hovercolor='#5c2dbf')
        self.btn_reset.label.set_color('white')
        self.btn_reset.label.set_fontweight('bold')
        self.btn_reset.on_clicked(lambda x: self.reset_simulation())
        
        # Info panel
        info_panel = self.fig.add_axes([0.58, 0.05, 0.39, 0.16])
        info_panel.axis('off')
        info_panel.set_facecolor('#0f1628')
        info_panel.text(0.05, 0.9, '💡 TIPS:', fontsize=10, fontweight='bold', color='#ffd600')
        info_panel.text(0.05, 0.7, '• Click FIND PATH to calculate route', fontsize=8, color='#c8d8f0')
        info_panel.text(0.05, 0.55, '• SIMULATE shows ambulance movement', fontsize=8, color='#c8d8f0')
        info_panel.text(0.05, 0.4, '• Traffic can change mid-simulation!', fontsize=8, color='#c8d8f0')
        info_panel.text(0.05, 0.25, '• Different algorithms find different paths', fontsize=8, color='#c8d8f0')
        
        # Add border
        rect = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02",
                               facecolor='#0f1628', edgecolor='#7c4dff', linewidth=1)
        info_panel.add_patch(rect)
    
    def add_button(self, label, x, y, color, callback):
        """Helper to create a button"""
        ax = self.fig.add_axes([x, y, 0.12, 0.06])
        btn = Button(ax, label, color=color, hovercolor='#ffffff')
        btn.label.set_color('white')
        btn.label.set_fontweight('bold')
        btn.label.set_fontsize(10)
        btn.on_clicked(callback)
        return btn
    
    def get_edge_color(self, cost):
        if cost <= 2:
            return '#00ff88'
        elif cost <= 5:
            return '#ffd600'
        elif cost <= 9:
            return '#ff7043'
        else:
            return '#ff1744'
    
    def visualize(self):
        """Visualize the grid"""
        self.ax_grid.clear()
        self.ax_grid.set_facecolor('#0a0e1a')
        self.ax_grid.set_xlim(-0.5, self.grid_size - 0.5)
        self.ax_grid.set_ylim(-0.5, self.grid_size - 0.5)
        self.ax_grid.set_aspect('equal')
        self.ax_grid.set_xticks([])
        self.ax_grid.set_yticks([])
        
        # Draw grid lines
        for i in range(self.grid_size + 1):
            self.ax_grid.axhline(y=i - 0.5, color='#2a3f6e', linewidth=0.5, alpha=0.2)
            self.ax_grid.axvline(x=i - 0.5, color='#2a3f6e', linewidth=0.5, alpha=0.2)
        
        # Draw roads
        drawn = set()
        for (n1, n2), cost in self.traffic_data.items():
            if (n2, n1) in drawn:
                continue
            drawn.add((n1, n2))
            r1, c1 = n1
            r2, c2 = n2
            if abs(r1-r2) + abs(c1-c2) == 1:
                x1, y1 = c1, self.grid_size - 1 - r1
                x2, y2 = c2, self.grid_size - 1 - r2
                color = self.get_edge_color(cost)
                width = 8 if cost > 8 else 6
                self.ax_grid.plot([x1, x2], [y1, y2], color=color, linewidth=width, alpha=0.9, zorder=1)
        
        # Draw visited path
        for n1, n2 in self.visited_edges:
            r1, c1 = n1
            r2, c2 = n2
            x1, y1 = c1, self.grid_size - 1 - r1
            x2, y2 = c2, self.grid_size - 1 - r2
            self.ax_grid.plot([x1, x2], [y1, y2], color='#7c4dff', linewidth=4, 
                            linestyle='--', alpha=0.6, zorder=2)
        
        # Draw planned path
        if self.current_path:
            for i in range(len(self.current_path)-1):
                r1, c1 = self.current_path[i]
                r2, c2 = self.current_path[i+1]
                x1, y1 = c1, self.grid_size - 1 - r1
                x2, y2 = c2, self.grid_size - 1 - r2
                self.ax_grid.plot([x1, x2], [y1, y2], color='#00e5ff', linewidth=3, 
                                linestyle='-', alpha=0.9, zorder=3)
                # Add arrow
                mid_x, mid_y = (x1+x2)/2, (y1+y2)/2
                dx, dy = (x2-x1)*0.15, (y2-y1)*0.15
                self.ax_grid.arrow(mid_x, mid_y, dx, dy, head_width=0.1, head_length=0.1,
                                  fc='#00e5ff', ec='#00e5ff', alpha=0.7, width=0.02)
        
        # Draw nodes
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                x, y = c, self.grid_size - 1 - r
                
                if (r,c) == self.start:
                    self.ax_grid.scatter(x, y, s=500, c='#2979ff', marker='s', 
                                        edgecolors='white', linewidth=2.5, zorder=5)
                    self.ax_grid.text(x, y, '🏥', ha='center', va='center', fontsize=18, zorder=6)
                    
                elif (r,c) == self.goal:
                    self.ax_grid.scatter(x, y, s=500, c='#ff1744', marker='s', 
                                        edgecolors='white', linewidth=2.5, zorder=5)
                    self.ax_grid.text(x, y, '🚨', ha='center', va='center', fontsize=18, zorder=6)
                    
                elif (r,c) == self.ambulance_pos and self.is_moving:
                    self.ax_grid.scatter(x, y, s=400, c='#ff3d57', marker='o', 
                                        edgecolors='white', linewidth=2.5, zorder=5)
                    self.ax_grid.text(x, y, '🚑', ha='center', va='center', fontsize=16, zorder=6)
                    
                else:
                    self.ax_grid.scatter(x, y, s=120, c='#1e2d50', marker='o', 
                                        edgecolors='#2a3f6e', linewidth=1.5, zorder=4)
        
        # Draw stats panel
        self.draw_stats_panel()
        
        plt.draw()
        plt.pause(0.01)
    
    def draw_stats_panel(self):
        """Draw statistics panel"""
        path_len = len(self.current_path) if self.current_path else 0
        path_cost_val = path_cost(self.current_path, self.traffic_data) if self.current_path else 0
        
        algorithm_names = {
            'bfs': 'BFS', 'dfs': 'DFS', 'ucs': 'UCS', 
            'astar': 'A*', 'hill_climb': 'Hill Climbing'
        }
        
        traffic_names = {
            'clear': '🌿 Clear Roads',
            'random_jam': '🎲 Random Jams',
            'rush_hour': '🕐 Rush Hour',
            'construction': '🚧 Construction',
            'accident': '💥 Accident',
            'spiral': '🌀 Spiral Jam'
        }
        
        stats_text = f"""
╔══════════════════════════════════════╗
║           📊 LIVE STATS              ║
╠══════════════════════════════════════╣
║ Algorithm:     {algorithm_names.get(self.current_algorithm, 'A*')}
║ Traffic:       {traffic_names.get(self.current_traffic_pattern, 'Clear')}
║ Grid Size:     {self.grid_size}×{self.grid_size}
║ Path Length:   {path_len}
║ Path Cost:     {path_cost_val:.1f}
║ Steps Taken:   {len(self.visited_edges)}
║ Nodes Explored:{self.nodes_explored}
║ Search Time:   {self.search_time:.1f}ms
║ Status:        {'🚑 IN TRANSIT' if self.is_moving else '✅ READY'}
╚══════════════════════════════════════╝

╔══════════════════════════════════════╗
║           🗺️ LEGEND                  ║
╠══════════════════════════════════════╣
║  🟢  Free Road     (Cost 1-2)        ║
║  🟡  Slow Traffic  (Cost 3-5)        ║
║  🟠  Heavy Jam     (Cost 6-9)        ║
║  🔴  Blocked       (Cost 10+)        ║
║  💜  Visited Path                     ║
║  ⭐  Planned Route                    ║
║  🏥  Hospital (Start)                 ║
║  🚨  Emergency (Goal)                 ║
║  🚑  Ambulance                        ║
╚══════════════════════════════════════╝
"""
        
        x_start = self.grid_size + 0.3
        y_start = self.grid_size - 0.5
        
        # Add background
        rect = FancyBboxPatch((x_start - 0.2, y_start - 8.5), 8.5, 9.5, 
                              boxstyle="round,pad=0.1",
                              facecolor='#0f1628', edgecolor='#00e5ff', 
                              linewidth=1.5, alpha=0.95)
        self.ax_grid.add_patch(rect)
        
        self.ax_grid.text(x_start, y_start, stats_text,
                         transform=self.ax_grid.transData, fontsize=8.5, 
                         verticalalignment='top', fontfamily='monospace',
                         color='#c8d8f0', zorder=10)
    
    def update_status(self, message, status_type="info"):
        """Update status bar"""
        colors = {
            "info": "#00e5ff",
            "success": "#00ff88",
            "warning": "#ffd600",
            "error": "#ff1744"
        }
        self.status_text.set_text(f"📡 {message}")
        self.status_text.set_color(colors.get(status_type, "#00e5ff"))
        plt.draw()
    
    def change_algorithm(self, algorithm):
        """Change the search algorithm"""
        self.current_algorithm = algorithm
        self.update_status(f"Algorithm changed to {algorithm.upper()}", "info")
        print(f"\n🔄 Algorithm changed to: {algorithm.upper()}")
        self.find_optimal_path()
    
    def set_traffic(self, pattern):
        """Apply different traffic pattern"""
        severity = random.randint(3, 8) if pattern != "clear" else 1
        self.traffic_data = generate_traffic(self.grid_size, pattern, severity)
        self.current_traffic_pattern = pattern
        self.visited_edges = []
        
        pattern_names = {
            'clear': 'Clear Roads', 'random_jam': 'Random Jams',
            'rush_hour': 'Rush Hour', 'construction': 'Construction',
            'accident': 'Major Accident', 'spiral': 'Spiral Jam'
        }
        
        self.update_status(f"Traffic: {pattern_names.get(pattern, pattern)}", "warning")
        print(f"\n🚦 Traffic changed to: {pattern_names.get(pattern, pattern)} (Severity: {severity})")
        self.find_optimal_path()
    
    def find_optimal_path(self):
        """Find optimal path using current algorithm"""
        print(f"\n🔍 Finding path using {self.current_algorithm.upper()}...")
        
        algorithms = {
            'bfs': lambda: bfs_search(self.ambulance_pos, self.goal, self.grid_size, self.traffic_data),
            'dfs': lambda: dfs_search(self.ambulance_pos, self.goal, self.grid_size, self.traffic_data),
            'ucs': lambda: ucs_search(self.ambulance_pos, self.goal, self.grid_size, self.traffic_data),
            'astar': lambda: astar_search(self.ambulance_pos, self.goal, self.grid_size, self.traffic_data),
            'hill_climb': lambda: hill_climbing_route(self.ambulance_pos, self.goal, self.grid_size, self.traffic_data)
        }
        
        search_func = algorithms.get(self.current_algorithm, algorithms['astar'])
        
        start_time = time.time()
        result = search_func()
        self.search_time = (time.time() - start_time) * 1000
        
        if self.current_algorithm == 'hill_climb':
            self.current_path, self.nodes_explored = result
        else:
            self.current_path, self.nodes_explored = result
        
        if self.current_path:
            cost = path_cost(self.current_path, self.traffic_data)
            self.update_status(f"Path found! Length: {len(self.current_path)}, Cost: {cost:.1f}", "success")
            print(f"   ✅ Path found!")
            print(f"   📏 Length: {len(self.current_path)} nodes")
            print(f"   💰 Total cost: {cost:.2f}")
            print(f"   🔍 Nodes explored: {self.nodes_explored}")
            print(f"   ⏱️ Time: {self.search_time:.2f}ms")
        else:
            self.update_status("No valid path found!", "error")
            print(f"   ❌ No valid path found!")
        
        self.visualize()
    
    def start_simulation(self):
        """Start step-by-step simulation"""
        if not self.current_path:
            self.update_status("No path found! Click FIND PATH first.", "warning")
            print("\n⚠️ No path found! Click 'FIND PATH' first.")
            return
        
        if self.is_moving:
            self.update_status("Simulation already running!", "warning")
            return
        
        self.stop_simulation()
        self.is_moving = True
        self.visited_edges = []
        self.ambulance_pos = self.start
        self.step_index = 0
        self.visualize()
        
        self.update_status("Simulation started! Ambulance en route...", "info")
        print("\n🚑 Starting simulation...")
        
        self.animation = FuncAnimation(self.fig, self.animate_step, interval=700, 
                                       repeat=False, cache_frame_data=False)
    
    def animate_step(self, frame):
        """Animate one step"""
        if not self.is_moving:
            return
            
        if self.step_index >= len(self.current_path) - 1:
            self.update_status("MISSION COMPLETE! Arrived at emergency!", "success")
            print("\n🎉 ARRIVED AT EMERGENCY! Mission complete!")
            self.is_moving = False
            if self.animation:
                self.animation.event_source.stop()
            return
        
        # Move ambulance
        next_pos = self.current_path[self.step_index + 1]
        edge = (self.current_path[self.step_index], next_pos)
        self.visited_edges.append(edge)
        self.ambulance_pos = next_pos
        self.step_index += 1
        
        cost = get_edge_cost(self.current_path[self.step_index-1], next_pos, self.traffic_data)
        self.update_status(f"Step {self.step_index}: Moved to {next_pos}", "info")
        print(f"📍 Step {self.step_index}: Moved to {next_pos} (Cost: {cost:.1f})")
        
        self.visualize()
        
        # Dynamic traffic change (15% chance)
        if random.random() < 0.15 and self.step_index > 0:
            self.update_status("Traffic changed! Recalculating...", "warning")
            print("\n⚠️ Traffic condition changed! Recalculating route...")
            
            # Add random traffic
            for _ in range(3):
                r, c = random.randint(0, self.grid_size-1), random.randint(0, self.grid_size-1)
                for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                        key = ((r,c), (nr,nc))
                        if key in self.traffic_data:
                            self.traffic_data[key] = min(self.traffic_data[key] + random.uniform(1, 2), 12)
            
            # Recalculate path
            new_path, _ = astar_search(self.ambulance_pos, self.goal, self.grid_size, self.traffic_data)
            if new_path and len(new_path) < len(self.current_path[self.step_index:]):
                self.current_path = [self.ambulance_pos] + new_path[1:]
                self.step_index = 0
                print("🔄 Route optimized!")
                self.visualize()
    
    def stop_simulation(self):
        """Stop the simulation"""
        if self.animation:
            self.animation.event_source.stop()
            self.animation = None
        self.is_moving = False
        self.update_status("Simulation stopped", "warning")
        print("\n⏹️ Simulation stopped.")
    
    def reset_simulation(self):
        """Reset everything"""
        self.stop_simulation()
        self.traffic_data = generate_traffic(self.grid_size, "clear")
        self.current_traffic_pattern = "clear"
        self.current_path = None
        self.visited_edges = []
        self.ambulance_pos = self.start
        self.step_index = 0
        self.nodes_explored = 0
        self.search_time = 0
        self.current_algorithm = "astar"
        self.update_status("System reset! Click FIND PATH to start", "info")
        print("\n🔄 Simulation reset!")
        self.find_optimal_path()

# ==================== MAIN ====================

def main():
    print("="*70)
    print("🚑 AMBULANCE AI - SMART CITY TRAFFIC NAVIGATION SYSTEM")
    print("="*70)
    print("\n📚 AI CONCEPTS DEMONSTRATED:")
    print("  ✓ Uninformed Search: BFS, DFS, Uniform Cost Search")
    print("  ✓ Informed Search: A* with Manhattan Heuristic")
    print("  ✓ Local Search: Hill Climbing Optimization")
    print("  ✓ CSP: Dynamic Traffic Constraints")
    print("  ✓ Real-time Path Recalculation")
    print("\n🎮 HOW TO USE:")
    print("  1. Click any ALGORITHM button (BFS, DFS, UCS, A*, Hill Climb)")
    print("  2. Click 'FIND PATH' to calculate route")
    print("  3. Click 'SIMULATE' to watch ambulance move")
    print("  4. Try different TRAFFIC SCENARIOS to see new paths")
    print("  5. Traffic can change DURING simulation for dynamic rerouting!")
    print("\n💡 The system automatically finds the initial path when started")
    print("="*70 + "\n")
    
    # Create and run simulation
    sim = AmbulanceSimulator(grid_size=8)
    plt.show()

if __name__ == "__main__":
    main()
    