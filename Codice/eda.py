import pandas as pd
import matplotlib
matplotlib.use('Agg') 
# Mi permette di poter visualizzare i risultati di matplotlib in ambiente wsl, 
# non usa l'ambiente grafico ma solo da terminale
import matplotlib.pyplot as plt

# Carico il dataset
dataset = pd.read_csv('./Data/creditcard.csv')

print(f"\nDistribuzione {"Class"}:")
print(dataset["Class"].value_counts())
print("\nValore percentuale:")
print(dataset["Class"].value_counts(normalize=True) * 100)


class_counts = dataset["Class"].value_counts()
sizes = class_counts.values.tolist()
explode = [0, 0.1] 

plt.figure(figsize=(8, 8)) 
plt.style.use('seaborn-v0_8-deep')
plt.pie(sizes, explode=explode, labels=['Non-Fraud', 'Fraud'],
        autopct='%1.1f%%')
plt.axis('equal')
plt.title(f'Distribuzione della classe Trget')
plt.savefig('./Figures/eda_dataset.png', dpi=300, bbox_inches='tight')
