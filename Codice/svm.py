from sklearn.svm import SVC
from sklearn.metrics import classification_report

from plot import plot_class_separation_quality, precision_recall_curve_plot


def svm_model(X_train, X_test, y_train, y_test, options, title):

    modello_svm = SVC(**options)
    modello_svm.fit(X_train, y_train)

    y_pred = modello_svm.predict(X_test)
    y_pred_proba = modello_svm.predict_proba(X_test)[:, 1]

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Non Frode", "Frode"],
        output_dict=True,
        zero_division=0,
    )

    precision_recall_curve_plot(y_test,y_pred_proba,title)
    plot_class_separation_quality(y_test,y_pred_proba,model_name=title)

    print(
        f"Precision: {report['Frode']['precision']:.2f} | Recall: {report['Frode']['recall']:.2f} | F1: {report['Frode']['f1-score']:.2f} | {title}"
    )
