"""
Visualize Feature Importance Comparison between 3 Models
"""

import matplotlib.pyplot as plt
import numpy as np

# Feature importance data
features = [
    'session_length',
    'is_in_history',
    'interaction_count',
    'history_click_score',
    'history_cart_score',
    'history_order_score',
    'last_interaction_time',
    'covisit_score',
    'recent_popularity',
    'global_popularity'
]

clicks_importance = [132, 18, 37, 54, 25, 3, 60, 138, 138, 85]
carts_importance = [85, 11, 18, 40, 12, 1, 43, 79, 76, 55]
orders_importance = [247, 28, 77, 105, 86, 35, 156, 134, 135, 137]

# Normalize to percentages
def normalize(importance):
    total = sum(importance)
    return [x / total * 100 for x in importance]

clicks_pct = normalize(clicks_importance)
carts_pct = normalize(carts_importance)
orders_pct = normalize(orders_importance)

# Create comparison plot
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Feature Importance Comparison: Clicks vs Carts vs Orders', fontsize=16, fontweight='bold')

# Clicks
ax1 = axes[0]
y_pos = np.arange(len(features))
bars1 = ax1.barh(y_pos, clicks_pct, color='#3498db')
ax1.set_yticks(y_pos)
ax1.set_yticklabels(features)
ax1.set_xlabel('Importance (%)', fontsize=11)
ax1.set_title('Clicks Model\n(23 trees)', fontsize=12, fontweight='bold')
ax1.invert_yaxis()
ax1.grid(axis='x', alpha=0.3)
for i, (bar, val) in enumerate(zip(bars1, clicks_pct)):
    ax1.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
             f'{val:.1f}%', va='center', fontsize=9)

# Carts
ax2 = axes[1]
bars2 = ax2.barh(y_pos, carts_pct, color='#e74c3c')
ax2.set_yticks(y_pos)
ax2.set_yticklabels([''] * len(features))
ax2.set_xlabel('Importance (%)', fontsize=11)
ax2.set_title('Carts Model\n(14 trees)', fontsize=12, fontweight='bold')
ax2.invert_yaxis()
ax2.grid(axis='x', alpha=0.3)
for i, (bar, val) in enumerate(zip(bars2, carts_pct)):
    ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
             f'{val:.1f}%', va='center', fontsize=9)

# Orders
ax3 = axes[2]
bars3 = ax3.barh(y_pos, orders_pct, color='#2ecc71')
ax3.set_yticks(y_pos)
ax3.set_yticklabels([''] * len(features))
ax3.set_xlabel('Importance (%)', fontsize=11)
ax3.set_title('Orders Model\n(38 trees)', fontsize=12, fontweight='bold')
ax3.invert_yaxis()
ax3.grid(axis='x', alpha=0.3)
for i, (bar, val) in enumerate(zip(bars3, orders_pct)):
    ax3.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
             f'{val:.1f}%', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('output/feature_importance_comparison.png', dpi=150, bbox_inches='tight')
print("✅ Saved: output/feature_importance_comparison.png")

# Create stacked bar chart
fig2, ax = plt.subplots(figsize=(14, 8))
x = np.arange(len(features))
width = 0.25

bars1 = ax.bar(x - width, clicks_pct, width, label='Clicks', color='#3498db', alpha=0.8)
bars2 = ax.bar(x, carts_pct, width, label='Carts', color='#e74c3c', alpha=0.8)
bars3 = ax.bar(x + width, orders_pct, width, label='Orders', color='#2ecc71', alpha=0.8)

ax.set_xlabel('Features', fontsize=12, fontweight='bold')
ax.set_ylabel('Importance (%)', fontsize=12, fontweight='bold')
ax.set_title('Feature Importance: Side-by-Side Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(features, rotation=45, ha='right')
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('output/feature_importance_side_by_side.png', dpi=150, bbox_inches='tight')
print("✅ Saved: output/feature_importance_side_by_side.png")

# Create heatmap
fig3, ax = plt.subplots(figsize=(12, 6))
data = np.array([clicks_pct, carts_pct, orders_pct])
im = ax.imshow(data, cmap='YlOrRd', aspect='auto')

ax.set_xticks(np.arange(len(features)))
ax.set_yticks(np.arange(3))
ax.set_xticklabels(features, rotation=45, ha='right')
ax.set_yticklabels(['Clicks', 'Carts', 'Orders'])
ax.set_title('Feature Importance Heatmap', fontsize=14, fontweight='bold')

# Add text annotations
for i in range(3):
    for j in range(len(features)):
        text = ax.text(j, i, f'{data[i, j]:.1f}%',
                      ha="center", va="center", color="black", fontsize=9)

plt.colorbar(im, ax=ax, label='Importance (%)')
plt.tight_layout()
plt.savefig('output/feature_importance_heatmap.png', dpi=150, bbox_inches='tight')
print("✅ Saved: output/feature_importance_heatmap.png")

print("\n📊 Visualization complete!")
print("   - Comparison chart: output/feature_importance_comparison.png")
print("   - Side-by-side: output/feature_importance_side_by_side.png")
print("   - Heatmap: output/feature_importance_heatmap.png")

