from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from plot import plot_class_separation_quality, precision_recall_curve_plot

def random_forest_model(X_train, X_test, y_train, y_test, options, title):

    modello_random_forest = RandomForestClassifier(**options)

    modello_random_forest.fit(X_train, y_train)

    y_pred = modello_random_forest.predict(X_test)
    y_pred_proba = modello_random_forest.predict_proba(X_test)[:, 1]

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Non Frode", "Frode"],
        output_dict=True,
        zero_division=0,
    )
    print(
        f"Precision: {report['Frode']['precision']:.2f} | Recall: {report['Frode']['recall']:.2f} | F1: {report['Frode']['f1-score']:.2f} | {title}"
    )

    # Opzionale, utile visualizzare i risultati per capire come si comporta
    # il modello.
    # conf_Matrix = confusion_matrix(y_test, y_pred)
    # print("\n--- Matrice di Confusione ---")
    # print(f"\t {'Frode':<15} {'Non Frode':<15} {'Predetto':<15}")
    # print(f"{'Frode':<15} {conf_Matrix[0, 0]:<15} {conf_Matrix[0, 1]:<15}")
    # print(f"{'Non Frode':<15} {conf_Matrix[1, 0]:<15} {conf_Matrix[1, 1]:<15}")

    # Serve per impostare una threshold custom
    custom_threshold = 0.2696
    y_pred_custom_threshold = (y_pred_proba >= custom_threshold).astype(int)
    report_custom_threshold = classification_report(
        y_test,
        y_pred_custom_threshold,
        target_names=["Non Frode", "Frode"],
        output_dict=True,
        zero_division=0,
    )
    print(
        f"Precision: {report_custom_threshold['Frode']['precision']:.2f} | Recall: {report_custom_threshold['Frode']['recall']:.2f} | F1: {report_custom_threshold['Frode']['f1-score']:.2f} | {title}_2"
    )

    precision_recall_curve_plot(y_test,y_pred_proba,title,threshold_default=custom_threshold)
    plot_class_separation_quality(y_test,y_pred_proba,model_name=title,threshold=custom_threshold)

    
    
