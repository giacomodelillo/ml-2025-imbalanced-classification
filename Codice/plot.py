import matplotlib
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score


def precision_recall_curve_plot(y_test, y_pred_proba, model_name="Model", delta_recall=0.02, threshold_default=0.5):
   
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)

    # Aggiungo +1 cosi ha la stessa lunghezza di precision/recall 
    # (Vedere documentazione sklearn: precision_recall_curve sezione returns)
    thresholds = np.append(thresholds, 1.0)
    avg_precision = average_precision_score(y_test, y_pred_proba)

    # Aggiungo 1e-10 al denominatore per evitare errrori se Precision+Recall è zero al denominatore
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)

    # Trovo l'indice della soglia con il massimo F1-score
    index_opt_f1 = np.argmax(f1_scores)
    threshold_opt = thresholds[index_opt_f1]
    precision_opt = precision[index_opt_f1]
    recall_opt = recall[index_opt_f1]
    f1_opt = f1_scores[index_opt_f1]

    plt.figure(figsize=(10, 7))
    plt.style.use('seaborn-v0_8-deep')
    plt.plot(recall, precision,lw=2, label=f'(AP = {avg_precision:.2f})')
    plt.plot(recall_opt, precision_opt, 'o',
             label=f'Threshold max F1: {threshold_opt:.4f}\n(P={precision_opt:.2f}, R={recall_opt:.2f}, F1={f1_opt:.2f})')


    # Punto con Recall - delta_recall 
    target_recall_lower = recall_opt - delta_recall if (recall_opt + delta_recall) >= 0 else 0
    idx_lower = np.argmin(np.abs(recall - target_recall_lower))
    threshold_lower = thresholds[idx_lower]
    precision_lower = precision[idx_lower]
    recall_lower = recall[idx_lower]
    f1_lower = f1_scores[idx_lower]
    plt.plot(recall_lower, precision_lower, 'o',
             label=f'Recall ofst 1 (-{delta_recall}): {threshold_lower:.4f}\n(P={precision_lower:.2f}, R={recall_lower:.2f}, F1={f1_lower:.2f})')
   

    # Punto con Recall + delta_recall 
    target_recall_upper = recall_opt + delta_recall if (recall_opt + delta_recall)<=1 else 1
    idx_upper = np.argmin(np.abs(recall - target_recall_upper))
    threshold_upper = thresholds[idx_upper]
    precision_upper = precision[idx_upper]
    recall_upper = recall[idx_upper]
    f1_upper = f1_scores[idx_upper]
    plt.plot(recall_upper, precision_upper, 'o',
             label=f'Recall ofst 2 (+{delta_recall}): {threshold_upper:.4f}\n(P={precision_upper:.2f}, R={recall_upper:.2f}, F1={f1_upper:.2f})')
   
    # Segno la soglia custom
    idx_custom_th = np.argmin(np.abs(thresholds - threshold_default))
    precision_custom = precision[idx_custom_th]
    recall_custom = recall[idx_custom_th]
    f1_05 = 2 * (precision_custom * recall_custom) / (precision_custom + recall_custom + 1e-10) # Calcolo F1 per questo punto

    plt.plot(recall_custom, precision_custom, 'D',
             label=f'Threshold ({threshold_default}):\n(P={precision_custom:.2f}, R={recall_custom:.2f}, F1={f1_05:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Curva Precision-Recall - {model_name}')
    plt.legend(loc="lower left", bbox_to_anchor=(0, 0.05))
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.grid(True,linestyle=':', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f'./Figures/{model_name}_PR_curve.png',dpi=300, bbox_inches='tight')

def plot_class_separation_quality(y_true, y_pred_proba, threshold=0.5, model_name="Model"):

    probas_positive_true_class = y_pred_proba[y_true == 1]
    probas_negative_true_class = y_pred_proba[y_true == 0]
    n_negative = len(probas_negative_true_class)
    n_positive = len(probas_positive_true_class)
    
    plt.figure(figsize=(7, 7))
    plt.style.use('seaborn-v0_8-deep')
    
    # Applico il jiter
    jitter_strength = min(0.15, max(0.02, 1000/max(n_negative, n_positive)))
    x_positions_negative = 0.5 * np.ones_like(probas_negative_true_class) + np.random.normal(0, jitter_strength, len(probas_negative_true_class))
    x_positions_positive = 0.5 * np.ones_like(probas_positive_true_class) + np.random.normal(0, jitter_strength, len(probas_positive_true_class))

    plt.scatter(x_positions_negative, probas_negative_true_class,
                s=35, alpha=1, 
                label=f'Non-Fraud', 
                edgecolors='none')
    plt.scatter(x_positions_positive, probas_positive_true_class,
                s=35, alpha=1, 
                label=f'Fraud', 
                edgecolors='none')
    
    # Threshold
    plt.axhline(y=threshold, color='red', linestyle='--', linewidth=2, alpha=0.8,
                label=f'{threshold:.2f}')
    
    correct_negative = np.sum(probas_negative_true_class < threshold)
    correct_positive = np.sum(probas_positive_true_class >= threshold)
    
    plt.text(0.02, 0.95, f'Identificati:\n• Non Frode: {correct_negative}/{n_negative} ({correct_negative/n_negative*100:.1f}%)\n• Frode: {correct_positive}/{n_positive} ({correct_positive/n_positive*100:.1f}%)', 
             transform=plt.gca().transAxes, verticalalignment='center',fontsize=8)
    
    plt.title(f'Class Separation Quality - {model_name}')
    plt.xlabel('Predicted Probability Distribution')
    plt.ylabel('Predicted Probability')
    plt.xticks([0.5], ['Campioni'])
    plt.xlim([0, 1])
    plt.ylim([-0.05, 1.05])
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.legend(loc='upper left', bbox_to_anchor=(0.02, 0.75))
    plt.tight_layout()
    plt.savefig(f'./Figures/{model_name}_CLS.png', dpi=300, bbox_inches='tight')