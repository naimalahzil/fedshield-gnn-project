# FedShield-GNN

### Détection de fraude financière robuste, fédérée, adaptative et explicable par réseaux de neurones sur graphes

*Projet – Intelligence Artificielle Avancée*
*École Nationale des Sciences Appliquées de Fès (ENSA Fès)*
*Année universitaire 2026–2027*

---

## 1. Présentation du projet

La fraude financière, notamment le blanchiment d'argent et les transactions illicites, constitue un enjeu majeur pour les institutions financières. Face à l'augmentation du volume des transactions et à la sophistication des comportements frauduleux, les méthodes classiques de détection atteignent certaines limites, en particulier lorsqu'elles analysent chaque transaction indépendamment de ses relations avec les autres.

Les transactions financières peuvent naturellement être représentées sous forme de graphes, dans lesquels les nœuds correspondent aux transactions et les arêtes représentent leurs relations. Cette représentation permet d'exploiter les dépendances structurelles et les comportements collectifs susceptibles de révéler des activités frauduleuses.

**FedShield-GNN** vise à concevoir un système intelligent de détection de fraude financière fondé sur les réseaux de neurones sur graphes (*Graph Neural Networks – GNN*). Le projet propose une approche intégrée combinant apprentissage fédéré, robustesse adversariale, apprentissage continu, explicabilité, calibration des prédictions et optimisation du modèle.

L'objectif est d'étudier la faisabilité d'un système de détection performant, respectueux de la confidentialité des données, résilient face aux comportements frauduleux adaptatifs et suffisamment léger pour envisager un déploiement dans un environnement opérationnel.

## 2. Objectifs scientifiques et techniques

Le projet s'articule autour de six axes complémentaires :

- **Détection sur graphes (T6)** : exploiter les relations entre transactions à travers des architectures GCN et GAT, et mesurer leur apport par rapport aux modèles classiques.
- **Explicabilité et fiabilité (T9)** : interpréter les prédictions à l'aide de GNNExplainer et SHAP, puis améliorer la calibration des probabilités.
- **Apprentissage fédéré (T10)** : simuler plusieurs institutions financières collaborant à l'entraînement d'un modèle commun sans centralisation de leurs données.
- **Robustesse adversariale (T11)** : évaluer la résistance du détecteur aux perturbations intentionnelles des caractéristiques contrôlables par un fraudeur et étudier l'adversarial training.
- **Intelligence artificielle efficace (T12)** : étudier la quantification INT8 afin de réduire la taille du modèle et d'évaluer son coût d'inférence.
- **Apprentissage continu (T13)** : adapter progressivement le modèle à l'évolution temporelle des comportements frauduleux tout en limitant l'oubli catastrophique grâce à l'EWC (*Elastic Weight Consolidation*).


## 3. Architecture méthodologique

FedShield-GNN suit un pipeline expérimental progressif dans lequel chaque étape exploite les résultats de la précédente.

| Étape | Thématique              | Approche                                              | Livrable expérimental                |
| ----- | ----------------------- | ----------------------------------------------------- | ------------------------------------ |
| 00    | Préparation des données | Chargement, prétraitement et partitionnement temporel | Graphe et ensembles d'évaluation     |
| 01    | GNN                     | Random Forest, GCN et GAT                             | Modèles de référence                 |
| 02    | Federated Learning      | FedAvg, partitions IID et non-IID                     | GCN fédéré                           |
| 03    | Adversarial ML          | FGSM et adversarial training                          | Modèle renforcé                      |
| 04    | Continual Learning      | Fine-tuning séquentiel et EWC                         | Modèle adaptatif                     |
| 05    | XAI & Calibration       | GNNExplainer, SHAP et temperature scaling             | Prédictions explicables et calibrées |
| 06    | Efficient AI            | Quantification dynamique INT8                         | Modèle optimisé                      |
| 07    | Synthèse                | Comparaison et étude d'ablation                       | Bilan expérimental global            |

Cette organisation permet d'évaluer individuellement la contribution de chaque mécanisme, ainsi que son impact sur les performances globales du système.

## 4. Jeu de données

### Elliptic Bitcoin Transaction Dataset

Le jeu de données principal utilisé est l'**Elliptic Data Set**, un benchmark de référence pour l'étude de la détection d'activités illicites sur les transactions Bitcoin.

Il présente les caractéristiques suivantes :

| Caractéristique                |                     Valeur |
| ------------------------------ | -------------------------: |
| Nombre de transactions         |                    203 769 |
| Nombre de relations            |                    234 355 |
| Nombre de caractéristiques     |                        166 |
| Nombre de périodes temporelles |                         49 |
| Classes                        | Licite, illicite, inconnue |

Les trois fichiers CSV nécessaires sont :

- `elliptic_txs_features.csv` : caractéristiques des transactions.
- `elliptic_txs_classes.csv` : étiquettes des transactions.
- `elliptic_txs_edgelist.csv` : relations entre transactions.

**Source du dataset :**

[Elliptic Bitcoin Dataset – Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)

**Article scientifique de référence :**

Weber et al. (2019), *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.*

[Consulter l'article scientifique](https://arxiv.org/abs/1908.02591)

### Dataset secondaire

Une extension expérimentale pourra être envisagée avec le jeu de données **IEEE-CIS Fraud Detection**, afin d'étudier la transférabilité des approches développées vers un contexte de fraude lié aux paiements électroniques.

[IEEE-CIS Fraud Detection – Kaggle](https://www.kaggle.com/c/ieee-fraud-detection)

### Organisation des données

Les fichiers du dataset doivent être téléchargés depuis Kaggle et placés dans Google Drive. Ils seront ensuite accessibles depuis les notebooks exécutés sur Google Colab.

Les données brutes ne sont pas incluses dans le dépôt GitHub.

## 5. Protocole expérimental et métriques

Compte tenu du fort déséquilibre entre les classes et de la présence de transactions non étiquetées, l'évaluation repose principalement sur les performances de détection de la classe illicite.

Le protocole temporel principal recommandé est :

| Ensemble     | Périodes  |
| ------------ | --------- |
| Entraînement | t1 – t29  |
| Validation   | t30 – t34 |
| Test         | t35 – t49 |

Le seuil de décision est sélectionné sur l'ensemble de validation, puis conservé pour l'évaluation finale sur le test.

Les métriques étudiées comprennent :

- **F1-score** : équilibre entre précision et rappel.
- **Precision** : proportion des alertes positives effectivement illicites.
- **Recall** : proportion des transactions illicites correctement détectées.
- **PR-AUC** : capacité de discrimination sur la classe minoritaire.
- **ECE** : erreur de calibration attendue.
- **Brier Score** : mesure de la qualité probabiliste des prédictions.
- **Latence d'inférence et taille du modèle** : évaluation de l'efficacité du déploiement.

La reproductibilité sera étudiée à travers plusieurs graines aléatoires (*random seeds*), avec présentation des moyennes et écarts-types.

## 6. Organisation du dépôt

```text
FedShield-GNN/
│
├── README.md
├── requirements.txt
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   ├── train.py
│   ├── federated.py
│   ├── attacks.py
│   ├── continual.py
│   ├── calibration.py
│   ├── explain.py
│   ├── quant.py
│   └── utils.py
│
├── notebooks/
│   ├── 00_data.ipynb
│   ├── 01_gnn.ipynb
│   ├── 02_federated.ipynb
│   ├── 03_adversarial.ipynb
│   ├── 04_continual.ipynb
│   ├── 05_xai_calibration.ipynb
│   ├── 06_quantization.ipynb
│   └── 07_synthese.ipynb
│
├── data/
│   └── .gitkeep
│
└── results/
    ├── 01_best_config.json
    └── 00_* … 07_*      (métriques CSV/JSON et figures de chaque étape)
```

**Organisation du développement :**

- `src/` centralise les modules Python réutilisables par les différents notebooks.
- `notebooks/` contient les expériences et les analyses exécutées sur Google Colab.
- `data/` est réservé aux données nécessaires au projet.
- `results/` accueille les métriques, les visualisations et les résultats expérimentaux.

Les notebooks importent les modules de `src/` et enregistrent les résultats dans `results/`. Les checkpoints sont sauvegardés sur Google Drive afin de préserver les modèles entraînés entre les sessions Colab.

## 7. Environnement technique

| Technologie       | Utilisation                          | Version utilisée |
| ----------------- | ------------------------------------ | ---------------- |
| Python            | Langage principal                    | 3.13             |
| PyTorch           | Apprentissage profond                | 2.14.1           |
| PyTorch Geometric | Construction et entraînement des GNN | 2.8.1            |
| NumPy             | Calcul numérique                     | 2.4.6            |
| Pandas            | Manipulation des données             | 2.2.3            |
| Scikit-learn      | Random Forest et métriques           | version de Colab |
| SHAP              | Explicabilité du Random Forest       | version de Colab |
| Matplotlib        | Visualisation des résultats          | version de Colab |
| Google Colab      | Environnement d'expérimentation      | GPU T4           |
| Google Drive      | Données, checkpoints, copie des résultats | –           |

Les versions sont celles de la dernière exécution complète (décembre 2026). Les versions de scikit-learn, SHAP et Matplotlib n'ont pas été relevées : les afficher avec `pip show scikit-learn shap matplotlib` dans Colab et compléter ce tableau et `requirements.txt`.

## 8. Installation et exécution

### Prérequis

- Un compte Google pour accéder à Google Colab et Google Drive.
- Le jeu de données Elliptic téléchargé depuis Kaggle.
- Un navigateur web et une connexion Internet.

### Exécution sur Google Colab

Les expériences sont organisées en notebooks indépendants et exécutables dans Google Colab.

Ordre recommandé :

1. Ouvrir `00_data.ipynb` et préparer le graphe.
2. Exécuter `01_gnn.ipynb` pour établir les modèles de référence.
3. Exécuter successivement les notebooks fédéré, adversarial et continual.
4. Réaliser les analyses d'explicabilité et de calibration.
5. Quantifier le modèle final.
6. Exécuter le notebook de synthèse pour comparer les résultats.

Chaque notebook contient les étapes nécessaires à son exécution, notamment l'installation des dépendances et le chargement des données.

### Matériel requis et temps d'exécution

Toutes les expériences rapportées ont été exécutées sur **Google Colab avec un GPU T4**. Le code tourne aussi sur CPU (la fiche le permet), mais plus lentement, surtout pour les étapes 01, 02 et 04. Les mesures de latence de l'étape 06 sont faites sur **CPU, 1 thread**, quel que soit l'appareil d'entraînement.

Temps approximatifs sur GPU T4, estimés à partir des durées affichées dans les notebooks (mode complet, `QUICK = False`) :

| Notebook | Durée approximative | Remarque |
| -------- | ------------------- | -------- |
| 00_data | 1–2 min | lecture des CSV, cache `.npz` sur Drive |
| 01_gnn | ≈ 10–15 min | grille GCN/GAT, 3 graines, Random Forest |
| 02_federated | ≈ 10 min | 3 répartitions, K et α, local seul |
| 03_adversarial | ≈ 6–8 min | 4 modèles × 3 graines, FGSM, PGD, ablation ε |
| 04_continual | ≈ 25 min | 9 méthodes × 5 graines |
| 05_xai_calibration | ≈ 5–10 min | calibration, 80 explications, SHAP |
| 06_quantization | ≈ 5–10 min | latence CPU 1 thread, 3 graines |
| 07_synthese | < 1 min | aucun entraînement |

Le GPU n'est pas strictement déterministe : relancer un notebook fait varier la troisième décimale des résultats. Les conclusions des notebooks donnent donc des valeurs arrondies, et les valeurs exactes sont dans `results/`.

## 8 bis. Résultats principaux

Rapport complet (brouillon) : [`rapport/rapport.md`](rapport/rapport.md).

Test t35–49, classe illicite, moyenne ± écart-type sur 3 graines (5 pour l'étape 4). Tableau complet : `results/07_tableau_ablation.csv`.

| Modèle | PR-AUC | F1 | Rappel sous FGSM (ε = 0,1) | Remarque |
| ------ | ------ | -- | -------------------------- | -------- |
| M0 Random Forest | 0,782 ± 0,002 | 0,785 ± 0,013 | – | meilleur détecteur, sans graphe |
| M1 GCN centralisé | 0,511 ± 0,017 | 0,549 ± 0,010 | 0,315 ± 0,036 | modèle du pipeline |
| M2 GCN fédéré (K = 5, non-IID) | 0,275 ± 0,055 | 0,325 ± 0,045 | 0,176 ± 0,028 | coût de la confidentialité |
| M3 GCN fédéré + AT | 0,272 ± 0,073 | 0,323 ± 0,035 | 0,230 ± 0,057 | |
| M3' GCN centralisé + AT | 0,500 ± 0,026 | 0,525 ± 0,020 | 0,379 ± 0,015 | base des étapes 5 et 6 |
| M6 M3' en INT8 (entrées écrêtées) | 0,487 ± 0,035 | 0,485 ± 0,052 | 0,526 (transfert, 1 graine) | 216 → 69 Ko, latence ×0,93 |

- **Graphe (T6) :** le Random Forest bat tous les GNN ; les 72 features agrégées encodent déjà le voisinage, et les GNN souffrent plus de la dérive temporelle.
- **Fédéré (T10) :** −0,24 de PR-AUC par rapport au centralisé, mais +0,07 par rapport à un entraînement local isolé.
- **Adversarial (T11) :** +0,06 de rappel sous attaque pour −0,01 de PR-AUC ; pas d'interaction avec le fédéré.
- **Continu (T13) :** EWC (λ = 100) réduit l'oubli de 0,134 à 0,104, dans le bruit entre graines ; le replay fait mieux (0,031) mais conserve des données passées.
- **Calibration (T9) :** Platt divise l'ECE sur l'illicite par 3,5 (0,069 → 0,020).
- **Quantification (T12) :** ×3,15 en taille, aucun gain de latence ; possible seulement avec écrêtage des entrées.

## 9. Limites et considérations scientifiques

- **Déséquilibre des classes** : la faible proportion de transactions illicites impose d'évaluer sur la classe illicite (PR-AUC, F1, rappel), pas sur l'exactitude.
- **Choix du modèle du pipeline** : le GCN à 3 couches a été retenu en connaissant les résultats de test (la configuration la mieux classée sur la validation surajustait t30–34).
- **Partitionnement fédéré** : la répartition aléatoire des nœuds coupe 63 à 87 % des arêtes selon K et appauvrit le graphe local (la répartition par périodes n'en coupe aucune, sans faire mieux) ; la simulation n'inclut ni réseau ni confidentialité différentielle.
- **Hypothèses adversariales** : le fraudeur ne modifie que les 93 features locales de ses transactions, sans contrainte de réalisme ; pas d'attaque sur la structure du graphe ; robustesse empirique, non certifiée.
- **Anonymisation des variables** : les explications désignent des colonnes, pas des indicateurs métier.
- **Dérive temporelle** : la prévalence d'illicites passe de 16,8 % (validation) à 6,5 % (test), et la période D (après t43) contient très peu d'illicites ; les performances ne se transposent pas telles quelles à d'autres périodes.
- **Reproductibilité** : 3 à 5 graines seulement, et GPU non déterministe ; un écart inférieur à l'écart-type n'est pas démontré. Les splits usuels d'Elliptic seraient affectés par une fuite d'information entre entraînement et test (*The Enemy of Reproducibility: What's Inside the Elliptic Bitcoin Dataset*, DFRWS USA 2026) : les résultats absolus sont à lire avec cette réserve.
- **Quantification** : post-entraînement uniquement ; le seuil de décision doit être réajusté après quantification.

## 10. Références scientifiques

1. Weber et al. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.*
2. Kipf & Welling (2017). *Semi-Supervised Classification with Graph Convolutional Networks.*
3. Veličković et al. (2018). *Graph Attention Networks.*
4. McMahan et al. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data.*
5. Goodfellow et al. (2015). *Explaining and Harnessing Adversarial Examples.*
6. Kirkpatrick et al. (2017). *Overcoming Catastrophic Forgetting in Neural Networks.*
7. Guo et al. (2017). *On Calibration of Modern Neural Networks.*
8. Ying et al. (2019). *GNNExplainer: Generating Explanations for Graph Neural Networks.*

---

# FedShield-GNN
### Vers une détection de fraude financière plus robuste, collaborative et fiable.###
*ENSA Fès · Projet intégrateur IA avancée · 2026–2027*
