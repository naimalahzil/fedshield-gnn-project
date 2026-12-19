# FedShield-GNN : détection de fraude sur graphe par GNN fédéré, robuste, adaptatif, explicable et quantifié

*Projet intégrateur – Intelligence Artificielle Avancée – ENSA Fès, 2026–2027*
*Équipe : [À COMPLÉTER : noms des trois membres] · Encadrant : [À COMPLÉTER]*

> **Brouillon.** Tous les chiffres viennent des fichiers de `results/` (dernière exécution complète des notebooks). Les passages marqués **[À COMPLÉTER]** ou **[À VÉRIFIER]** demandent une intervention de l'équipe. Les figures sont référencées par leur chemin dans le dépôt.

---

## Résumé

Nous étudions la détection de transactions illicites sur le graphe de transactions Bitcoin Elliptic (203 769 nœuds, 234 355 arêtes, 49 pas de temps). Partant d'un réseau de neurones sur graphe (GCN), nous ajoutons successivement cinq mécanismes : apprentissage fédéré entre plusieurs banques simulées, entraînement adversarial contre un fraudeur qui modifie ses propres transactions, apprentissage continu avec EWC, calibration des probabilités avec explications, et quantification INT8. Chaque mécanisme est évalué par ce qu'il apporte et ce qu'il coûte, sur un protocole temporel commun (entraînement t1–29, validation t30–34, test t35–49) et sur 3 à 5 graines.

Les résultats principaux sont les suivants. Un Random Forest sans graphe reste le meilleur détecteur (PR-AUC 0,782 contre 0,511 pour le GCN), car les features agrégées encodent déjà le voisinage. La fédération est le mécanisme le plus coûteux (−0,24 de PR-AUC), mais elle fait mieux qu'un entraînement isolé par banque. L'entraînement adversarial est le meilleur compromis : il double presque le rappel sous attaque forte (0,13 → 0,30 à ε = 0,2) pour une perte de PR-AUC de 0,011. EWC réduit l'oubli dans le sens attendu, sans que l'écart soit démontré avec 5 graines. La calibration de Platt divise l'erreur de calibration sur la classe illicite par 3,5. La quantification INT8 réduit la taille du modèle par 3,15 sans gain de latence, et n'est possible qu'en écrêtant les entrées.

---

## 1. Introduction et problématique

### 1.1 Contexte

Le blanchiment d'argent par cryptomonnaies laisse une trace publique : chaque transaction Bitcoin dépense les sorties de transactions précédentes, ce qui forme un graphe. Une transaction illicite n'est souvent pas suspecte en elle-même, mais par ses relations (chaînes de mélange, regroupements, transferts rapides). Les réseaux de neurones sur graphes (GNN) sont conçus pour exploiter ces relations.

Un détecteur déployé dans une institution financière doit cependant satisfaire d'autres contraintes que la seule performance :

- **confidentialité** : plusieurs banques voudraient apprendre ensemble sans partager leurs données clients ;
- **robustesse** : le fraudeur s'adapte au détecteur et modifie ses transactions pour l'éviter ;
- **stabilité dans le temps** : les schémas de fraude évoluent (fermeture d'un marché noir, nouveaux circuits) ;
- **confiance** : un analyste doit pouvoir lire un score comme une probabilité et comprendre une alerte ;
- **coût de déploiement** : le modèle doit être léger.

### 1.2 Question de recherche

*Peut-on construire un détecteur de fraude sur graphe qui réponde à ces cinq contraintes, et que coûte chacune d'elles en performance de détection ?*

Plutôt que six mini-projets indépendants, nous construisons un **pipeline unique** : chaque étape reprend le modèle de la précédente et mesure ce que le nouveau mécanisme apporte ou coûte (figure 1). Le résultat final est un tableau d'ablation (section 5.7).

### 1.3 Contributions

[À COMPLÉTER : relire et ajuster]

1. Un protocole d'évaluation temporel commun à toutes les étapes, avec seuil choisi sur la validation et plusieurs graines.
2. Une mesure du coût de la fédération sur graphe, avec un diagnostic : la perte d'arêtes entre banques n'explique pas l'essentiel de la dégradation.
3. Un modèle de menace explicite et une évaluation de l'entraînement adversarial, en centralisé et en fédéré, vérifiée par PGD.
4. Une analyse de la calibration montrant que la perte pondérée crée un décalage de prior que le temperature scaling seul ne corrige pas.
5. Un diagnostic de l'échec de la quantification dynamique INT8 (étendue des entrées) et une correction par écrêtage.

```mermaid
flowchart LR
    D["00 Données<br/>Elliptic, splits temporels"] --> G["01 GNN (T6)<br/>RF, GCN, GAT"]
    G --> F["02 Fédéré (T10)<br/>FedAvg, K banques"]
    F --> A["03 Adversarial (T11)<br/>FGSM, PGD, AT"]
    A --> C["04 Continu (T13)<br/>EWC, replay"]
    A --> X["05 Confiance (T9)<br/>calibration, explications"]
    X --> Q["06 Léger (T12)<br/>INT8"]
    C --> S["07 Synthèse<br/>tableau d'ablation"]
    Q --> S
```

*Figure 1 – Pipeline. Les étapes 5 et 6 partent du modèle durci de l'étape 3 (et non du modèle continu, qui a vu les données de test, voir section 3.3).*

---

## 2. État de l'art

**Détection de fraude sur Elliptic.** Weber et al. (2019) publient le jeu Elliptic et comparent régression logistique, Random Forest et GCN. Ils observent déjà que le Random Forest bat le GCN, et que tous les modèles s'effondrent après la fermeture d'un marché noir (autour du pas de temps 43). Notre étude retrouve ces deux constats.

**Réseaux de neurones sur graphes.** Le GCN (Kipf et Welling, 2017) agrège les représentations des voisins avec une normalisation par les degrés. Le GAT (Veličković et al., 2018) apprend des poids d'attention par arête, ce qui permet d'ignorer des voisins peu informatifs.

**Apprentissage fédéré.** FedAvg (McMahan et al., 2017) moyenne les poids de modèles entraînés localement, pondérés par la taille des données locales. Sur des graphes, la partition entre clients coupe des arêtes, ce qui appauvrit le voisinage visible par chaque client.

**Robustesse adversariale.** FGSM (Goodfellow et al., 2015) perturbe l'entrée dans la direction du signe du gradient. PGD (Madry et al., 2018) itère cette étape et sert de vérification : si PGD fait beaucoup mieux que FGSM, la robustesse apparente vient d'un masquage de gradient. L'entraînement adversarial ajoute les exemples perturbés à la perte.

**Apprentissage continu.** EWC (Kirkpatrick et al., 2017) pénalise l'éloignement des poids importants pour les tâches passées, l'importance étant estimée par la diagonale de la matrice de Fisher.

**Calibration et explicabilité.** Guo et al. (2017) montrent que les réseaux modernes sont mal calibrés et proposent le temperature scaling ; la méthode de Platt ajuste en plus un décalage. GNNExplainer (Ying et al., 2019) apprend un masque sur les arêtes et les features qui préserve la prédiction ; SHAP (Lundberg et Lee, 2017) attribue la prédiction d'un modèle aux features.

[À COMPLÉTER : le guide demande 3 à 5 références dans l'état de l'art. Choisir et, si possible, ajouter un travail récent sur la fédération de GNN.]

---

## 3. Données et protocole

### 3.1 Le jeu Elliptic

| Caractéristique | Valeur |
| --- | --- |
| Transactions (nœuds) | 203 769 |
| Relations (arêtes) | 234 355 (468 710 une fois le graphe rendu non orienté) |
| Features | 165 : 93 locales (`f0`–`f92`) et 72 agrégées sur le voisinage à un saut |
| Pas de temps | 49, sans aucune arête entre pas de temps |
| Étiquettes | 4 545 illicites, 42 019 licites, 157 205 inconnues (77 %) |

Les illicites représentent 9,8 % des nœuds étiquetés et 2,2 % du total. Le graphe est très creux (degré moyen 2,3, médian 2, maximum 473). Les vérifications du notebook 00 sont toutes passées : aucune arête entre pas de temps, aucune boucle, aucun nœud en double, aucun recouvrement entre les ensembles.

### 3.2 Protocole commun

| Ensemble | Pas de temps | Nœuds étiquetés | Illicites | Taux |
| --- | --- | --- | --- | --- |
| Entraînement | 1–29 | 26 381 | 2 871 | 10,9 % |
| Validation | 30–34 | 3 513 | 591 | 16,8 % |
| Test | 35–49 | 16 670 | 1 083 | 6,5 % |

- **Split temporel** : on entraîne sur le passé et on teste sur le futur, sans fuite temporelle. Les nœuds non étiquetés restent dans le graphe (ils propagent l'information) mais ne comptent ni dans la perte ni dans les métriques.
- **Standardisation** des features avec les statistiques du seul entraînement.
- **Perte** : entropie croisée pondérée, poids de la classe illicite 8,19 (rapport licites/illicites de l'entraînement).
- **Métriques** sur la classe illicite : PR-AUC (principale, indépendante du seuil), F1, précision, rappel. L'exactitude n'est pas utilisée (un modèle qui ne signale rien a 93,5 % d'exactitude sur le test).
- **Seuil de décision** choisi sur la validation (F1 maximal), puis fixé pour le test.
- **Graines** : 3 (5 pour l'apprentissage continu) ; on rapporte moyenne ± écart-type.
- **Matériel** : Google Colab, GPU T4 ; latences mesurées sur CPU, 1 thread.

**Dérive.** La prévalence passe de 16,8 % en validation à 6,5 % en test, et les features agrégées dérivent le plus (jusqu'à 4,3 écarts-types d'écart de moyenne entre entraînement et test pour `f105`). La validation n'est donc qu'un indicateur imparfait du test, ce qui pèse sur toute sélection de modèle (section 3.3).

### 3.3 Choix du modèle du pipeline

La grille de l'étape 1 (GCN et GAT, 1 à 4 couches, avec ou sans connexions résiduelles, dropout 0,1 à 0,5) désigne comme meilleur GCN sur la validation une configuration à 4 couches résiduelles (PR-AUC de validation 0,93). Sur le test, elle fait nettement moins bien (≈ 0,40) que le GCN simple à 3 couches (≈ 0,51) : le réglage surajuste la période t30–34.

**Nous avons retenu le GCN à 3 couches, 128 unités, sans connexions résiduelles, dropout 0,3, toutes features.** Ce choix a été fait **en connaissant les résultats de test** : c'est une entorse au protocole, que nous signalons ici plutôt que de la cacher. Il ne profite à aucun mécanisme en particulier, puisque toutes les étapes suivantes partent du même modèle.

L'apprentissage continu (étape 4) utilise un autre découpage (section 4.4) qui couvre aussi t35–49 : le modèle continu a vu ces pas de temps et ne peut plus être évalué sur le test commun. C'est pourquoi les étapes 5 et 6 repartent du modèle de l'étape 3.

### 3.4 Limite sur le jeu lui-même

[À VÉRIFIER : lire l'article avant de conclure.] D'après le résumé de *The Enemy of Reproducibility: What's Inside the Elliptic Bitcoin Dataset* (DFRWS USA 2026), les splits usuels d'Elliptic souffriraient d'une fuite d'information entre entraînement et test. Nos résultats absolus doivent être lus avec cette réserve ; les comparaisons entre mécanismes, faites sur le même protocole, y sont moins sensibles.

---

## 4. Méthodes

### 4.1 GNN et baselines (T6)

- **Random Forest** : 200 arbres, sur toutes les features ou sur les 93 features locales seules.
- **GCN et GAT** : L ∈ {1, 2, 3, 4} couches de 128 unités, ReLU, dropout ; tête linéaire à 2 classes. Adam (lr 10⁻³, weight decay 5·10⁻⁴), 150 époques au plus, arrêt anticipé sur la PR-AUC de validation.
- La comparaison **toutes features / features locales seules** isole l'apport du graphe : les 72 features agrégées encodent déjà le voisinage à un saut.

### 4.2 Apprentissage fédéré (T10)

K banques simulées entraînent le même GCN avec **FedAvg** : à chaque tour, chaque banque part du modèle global, fait 3 époques locales (Adam, lr 10⁻³), puis le serveur moyenne les poids, pondérés par le nombre de nœuds étiquetés d'entraînement. 100 tours au plus, arrêt anticipé (patience 10) sur une validation côté serveur.

Trois répartitions des nœuds entre banques (les nœuds non étiquetés sont répartis au hasard) :

- **IID** : répartition aléatoire ;
- **non-IID** : part d'illicites par banque tirée selon Dirichlet(α), α ∈ {0,1 ; 0,5 ; 5} ;
- **temporelle** : chaque banque reçoit des pas de temps entiers (aucune arête coupée, mais un décalage temporel entre banques).

Chaque banque ne voit que le sous-graphe de ses propres nœuds. Nous mesurons la **part d'arêtes perdues** par rapport au graphe d'entraînement complet. Références : centralisé (borne haute) et **local seul** (chaque banque entraîne seule, sans fédération).

### 4.3 Robustesse adversariale (T11)

**Modèle de menace.** Le fraudeur contrôle les **93 features locales de ses propres transactions** et veut qu'elles soient classées licites. Il ne contrôle ni les features agrégées (calculées sur ses voisins) ni la structure du graphe. Les features étant anonymisées, l'hypothèse que `f0`–`f92` sont modifiables est un **choix de modélisation**. La perturbation est bornée par ε écarts-types par feature et reste dans l'intervalle observé sur les données.

- **Attaques** : FGSM, et PGD à 10 pas en vérification ; attaque en boîte blanche sur toutes les transactions illicites du test ; seuil du défenseur fixé sans attaque.
- **Mesure** : rappel illicite sous attaque (1 − rappel = taux d'évasion), pour ε ∈ {0 ; 0,01 ; 0,02 ; 0,05 ; 0,1 ; 0,2 ; 0,5}.
- **Entraînement adversarial (AT)** : à chaque époque, perte = CE(propre) + CE(FGSM, ε = 0,1) sur les illicites d'entraînement. En fédéré, chaque banque le fait localement.
- Plan factoriel 2 × 2 : {centralisé, fédéré} × {sans AT, avec AT}.

### 4.4 Apprentissage continu avec EWC (T13)

Le temps est découpé en quatre périodes apprises dans l'ordre A → B → C → D :

| Période | Entraînement | Validation | Test | Illicites (entr. / val. / test) |
| --- | --- | --- | --- | --- |
| A | t1–10 | t11–12 | t13–14 | 524 / 147 / 334 |
| B | t15–24 | t25–26 | t27–28 | 1 214 / 214 / 109 |
| C | t29–38 | t39–40 | t41–42 | 1 286 / 193 / 355 |
| D | t43–46 | t47 | t48–49 | 55 / 22 / 92 |

Méthodes comparées, à partir du même modèle durci (AT, ε = 0,1) : **naïf** (fine-tuning séquentiel, borne basse), **EWC** avec λ ∈ {1, 10, …, 10⁵} et Fisher diagonale estimée sur 300 nœuds, **replay** (20 % des pas de temps passés rejoués), **joint** (réentraînement sur toutes les périodes vues, borne haute).

On note R[i][j] la PR-AUC sur le test de la période j après l'apprentissage de la période i. Métriques : PR-AUC moyenne finale, **oubli** (meilleure PR-AUC passée moins PR-AUC finale), *backward transfer*, plasticité (PR-AUC sur la période qu'on vient d'apprendre). λ est choisi sur la validation des périodes.

### 4.5 Calibration et explicabilité (T9)

**Calibration** du modèle centralisé durci, ajustée sur la validation : correction de prior (soustraire log 8,19 = 2,10 au logit illicite, pour annuler l'effet de la perte pondérée), temperature scaling, les deux combinés, et Platt (échelle et décalage). Un « oracle » ajusté sur le test donne la meilleure valeur atteignable. Mesures : ECE sur la probabilité d'illicite (15 bins d'effectif égal), ECE classique, Brier, NLL.

**Décision par coût** : avec une probabilité calibrée, le seuil optimal vaut c_FP / (c_FP + c_FN). Comparé au seuil F1-max de la validation pour des rapports de coût c_FN/c_FP de 1, 5, 10 et 20.

**Explications** : 80 alertes du test (vrais positifs, faux positifs, faux négatifs) expliquées par GNNExplainer et gradient × entrée sur le sous-graphe à k sauts ; importance globale comparée à SHAP (TreeExplainer) sur le Random Forest ; fidélité mesurée par une courbe de suppression (on remet à la moyenne les k features les mieux classées et on mesure la chute de probabilité).

### 4.6 Quantification (T12)

Quantification dynamique post-entraînement de PyTorch (poids en INT8 par canal, activations quantifiées à la volée). Les couches de convolution de PyG utilisent une couche linéaire propre que la quantification ne remplace pas : nous construisons un modèle d'inférence équivalent avec `nn.Linear`, vérifions l'égalité des sorties (écart maximal des logits : 0), puis quantifions.

Variantes comparées : FP32, INT8 poids seuls (simulé), INT8 dynamique par tenseur, par canal, et **INT8 dynamique avec écrêtage des entrées** au quantile 0,999 du train (±13,5 écarts-types), plus le contrôle FP32 avec les mêmes entrées écrêtées. Mesures : taille du fichier de poids, latence (médiane sur 15 passes, CPU 1 thread), performance au seuil FP32 conservé, robustesse par attaque transférée depuis le modèle FP32.

---

## 5. Expériences et résultats

### 5.1 Que rapporte le graphe ? (T6)

| Modèle | Features | PR-AUC | F1 | Précision | Rappel |
| --- | --- | --- | --- | --- | --- |
| Random Forest | toutes | **0,782 ± 0,002** | **0,785 ± 0,013** | 0,853 | 0,727 |
| Random Forest | locales | 0,771 ± 0,001 | 0,781 ± 0,024 | 0,875 | 0,707 |
| GAT (L = 3) | locales | 0,636 ± 0,003 | 0,595 ± 0,014 | 0,566 | 0,630 |
| GAT (L = 3) | toutes | 0,517 ± 0,054 | 0,521 ± 0,028 | 0,630 | 0,456 |
| GCN du pipeline (L = 3) | toutes | 0,511 ± 0,017 | 0,549 ± 0,010 | 0,629 | 0,490 |
| GCN (L = 4, résiduel) | toutes | 0,404 ± 0,055 | 0,451 ± 0,033 | 0,483 | 0,422 |

*Test t35–49, 3 graines. Source : `results/01_runs.csv`, `results/03_robustness_fgsm.csv` (GCN du pipeline). Figure : `results/01_comparaison.png`.*

- **Le Random Forest domine**, comme dans l'article original, avec une variance très faible. Retirer les features agrégées ne lui coûte presque rien (0,782 → 0,771).
- **L'attention aide** : avec les features locales, le GAT dépasse le GCN d'environ 0,2 de PR-AUC (0,636 contre ≈ 0,42).
- **Les features agrégées nuisent au GAT** : avec elles, sa PR-AUC baisse (0,636 → 0,517) et devient instable (écart-type ×18). Le GNN recalcule à sa façon une information de voisinage déjà présente dans ces features, et ces features sont aussi celles qui dérivent le plus dans le temps.
- **Les GNN souffrent plus de la dérive** : entre validation et test, le Random Forest perd environ 0,21 de PR-AUC, le GAT local 0,27, le GCN réglé 0,52.

**Contribution de T6.** Sans la comparaison avec et sans le graphe, on ne saurait pas que, sur Elliptic, l'information du voisinage est déjà dans les features. Le graphe reste nécessaire pour les étapes suivantes : il structure la fédération (arêtes coupées), la propagation d'une attaque et les explications.

### 5.2 Que coûte la confidentialité ? (T10)

| Méthode (K = 5) | PR-AUC | F1 | Rappel | Arêtes perdues |
| --- | --- | --- | --- | --- |
| Centralisé | **0,511 ± 0,017** | 0,546 ± 0,014 | 0,503 | 0 % |
| Fédéré IID | 0,281 ± 0,047 | 0,319 ± 0,055 | 0,279 | 80 % |
| Fédéré non-IID (α = 0,5) | 0,275 ± 0,054 | 0,325 ± 0,046 | 0,303 | 78 % |
| Fédéré temporel | 0,299 ± 0,031 | 0,339 ± 0,067 | 0,474 ± 0,232 | 0 % |
| Local seul IID | 0,217 ± 0,026 | 0,270 ± 0,010 | 0,261 | – |
| Local seul non-IID | 0,199 ± 0,016 | 0,245 ± 0,015 | 0,333 | – |

*Source : `results/02_summary.csv`, `results/02_fed_runs.csv`. Figures : `results/02_resultats.png`, `results/02_partitions.png`, `results/02_alpha.png`.*

- **Coût** : la fédération fait perdre 0,21 à 0,24 de PR-AUC (−41 % à −46 %), quelle que soit la répartition ; les trois répartitions ne se distinguent pas avec 3 graines.
- **Intérêt** : le fédéré fait mieux que le local seul d'environ 0,07 (0,281 contre 0,217 en IID ; 0,275 contre 0,199 en non-IID). Une banque seule a peu d'illicites ; en non-IID, une banque en a seulement 7.
- **Les arêtes perdues n'expliquent pas l'essentiel** : la répartition temporelle ne coupe aucune arête et ne fait pas mieux que l'IID, qui en coupe 80 %. La perte vient plutôt de l'optimisation fédérée : dérive des modèles locaux et arrêt anticipé précoce (13 à 23 tours en non-IID et en temporel).
- **Nombre de banques** (non-IID) : 0,318 (K = 3), 0,275 (K = 5), 0,226 (K = 10), avec 63 %, 78 % et 87 % d'arêtes perdues. La tendance est cohérente, mais l'écart K = 3 / K = 5 reste dans le bruit.
- **Hétérogénéité** : le cas le plus déséquilibré est le pire (α = 0,1 : PR-AUC 0,212, rappel 0,142) ; au-delà, l'effet est faible (α = 0,5 : 0,275 ; α = 5 : 0,261).
- **Convergence** : en IID, la PR-AUC de validation du fédéré rejoint celle du centralisé (≈ 0,83) en 50 à 70 tours, sans que ce niveau se retrouve au test.

**Contribution de T10.** Sans la fédération, plusieurs banques ne pourraient pas collaborer sans partager leurs données ; l'étape mesure le prix de cette collaboration (≈ −0,24 de PR-AUC) et montre qu'il reste préférable à l'isolement.

### 5.3 Un fraudeur peut-il contourner le détecteur ? (T11)

**Rappel illicite sous attaque FGSM** (3 graines) :

| Modèle | ε = 0 | 0,05 | 0,1 | 0,2 | 0,5 |
| --- | --- | --- | --- | --- | --- |
| Centralisé | 0,490 | 0,413 | 0,315 | 0,134 | 0,008 |
| Centralisé + AT | 0,452 | 0,422 | **0,379** | **0,304** | 0,078 |
| Fédéré | 0,303 | 0,236 | 0,176 | 0,082 | 0,006 |
| Fédéré + AT | 0,300 | 0,267 | 0,230 | 0,176 | 0,045 |

*Source : `results/03_robustness_fgsm.csv`, `results/03_recall_table.csv`. Figures : `results/03_robustesse.png`, `results/03_menace.png`, `results/03_ablation.png`.*

- **Le modèle standard est fragile** : une perturbation de 0,1 écart-type sur les features locales fait perdre plus du tiers des fraudes détectées (0,490 → 0,315) ; à ε = 0,5, presque toutes passent.
- **L'AT fonctionne, presque gratuitement** : en centralisé, +0,064 de rappel à ε = 0,1 et +0,17 à ε = 0,2, pour −0,011 de PR-AUC sans attaque (0,511 → 0,500, dans le bruit). Le temps d'entraînement est multiplié par 2,5.
- **Pas d'interaction avec le fédéré** : l'effet de l'AT est du même signe et de même ampleur en fédéré (+0,054 de rappel à ε = 0,1, −0,003 de PR-AUC).
- **Vérification PGD** : PGD à 10 pas ne fait pas mieux que FGSM (écart de rappel d'au plus 0,013) : la robustesse n'est pas un artefact de masquage de gradient.
- **Choix d'ε d'entraînement** (graine 0) : 0,02 à 0,1 donnent le gain sans perte de PR-AUC ; 0,3 dégrade la PR-AUC (0,531 → 0,489). L'ε de 0,1 avait été fixé avant de voir ces résultats.
- **Sensibilité au modèle de menace** : si le fraudeur peut aussi modifier les features agrégées, le rappel du modèle standard tombe à ≈ 0,13 dès ε = 0,1. Le modèle s'appuie fortement sur ces features, ce que confirment les explications (section 5.5).

**Contribution de T11.** Sans cette étape, on ignorerait que le détecteur peut être contourné avec des modifications minimes, et qu'un durcissement peu coûteux en double presque la résistance à ε = 0,2.

### 5.4 Le modèle reste-t-il bon dans le temps ? (T13)

| Méthode | PR-AUC finale moyenne | Oubli | Backward transfer | Plasticité |
| --- | --- | --- | --- | --- |
| Naïf | 0,660 ± 0,041 | 0,134 ± 0,079 | −0,103 | 0,738 |
| EWC (λ = 100) | 0,682 ± 0,024 | 0,104 ± 0,043 | −0,075 | 0,738 |
| Replay (20 %) | 0,748 ± 0,025 | 0,031 ± 0,020 | −0,001 | 0,748 |
| Joint (borne haute) | **0,766 ± 0,005** | 0,004 ± 0,008 | +0,033 | 0,742 |

*5 graines. Source : `results/04_summary.csv`, `results/04_runs.csv`. Figures : `results/04_matrices_R.png`, `results/04_lambda.png`.*

- **L'oubli est réel et concentré sur la transition C → D** : avec le fine-tuning naïf, la PR-AUC sur C passe de 0,81 à 0,55 après l'apprentissage de D. Les périodes se ressemblent peu : un modèle appris sur A n'atteint que 0,34 sur C et 0,24 sur D.
- **EWC va dans le bon sens, sans preuve** : oubli 0,134 → 0,104 et PR-AUC finale 0,660 → 0,682, sans perte de plasticité ; il comble environ 20 % de l'écart entre naïf et joint, mais l'écart est inférieur à l'écart-type du naïf. EWC réduit aussi la variabilité entre graines (écart-type de l'oubli 0,043 contre 0,079).
- **Compromis stabilité/plasticité** : quand λ augmente, l'oubli baisse (0,034 à λ = 10⁴) mais le modèle apprend moins bien (plasticité 0,666), et la PR-AUC finale chute (0,587 à λ = 10⁵).
- **Le replay fait beaucoup mieux** (environ 83 % de l'écart comblé) mais oblige à conserver des données brutes du passé, ce qui contredit l'objectif de confidentialité ; EWC n'en garde aucune.
- **Lien avec T11** : l'AT augmente l'oubli du naïf (0,098 sans, 0,134 avec). Le meilleur modèle sans mémoire est le naïf sans AT (0,686), au niveau d'EWC avec AT (0,682). L'apport défendable d'EWC est donc de **compenser l'oubli supplémentaire causé par le durcissement**.
- **La période D** (après la fermeture d'un marché noir, autour de t43) reste difficile pour toutes les méthodes : même le joint n'y dépasse pas 0,47, avec 55 illicites d'entraînement seulement.

**Contribution de T13.** Sans cette étape, on ne verrait pas qu'un modèle réentraîné naïvement perd jusqu'à 0,26 de PR-AUC sur une ancienne période ; EWC atténue cet oubli sans stocker de données passées.

### 5.5 Peut-on se fier au score et comprendre une alerte ? (T9)

**Calibration** (modèle centralisé durci, test, 3 graines) :

| Méthode | ECE illicite | ECE classique | Brier | NLL | Probabilité moyenne |
| --- | --- | --- | --- | --- | --- |
| Brut | 0,069 ± 0,004 | 0,032 | 0,065 | 0,254 | 0,116 |
| Prior | 0,030 ± 0,003 | 0,026 | 0,044 | 0,217 | 0,055 |
| Température | 0,079 ± 0,012 | **0,013** | 0,064 | 0,227 | 0,141 |
| Prior + température | 0,024 ± 0,002 | 0,018 | 0,043 | 0,180 | 0,068 |
| **Platt** | **0,020 ± 0,002** | 0,018 | **0,043** | **0,178** | 0,063 |
| Oracle (ajusté sur le test) | 0,013 ± 0,002 | 0,012 | 0,043 | 0,166 | 0,065 |

*Prévalence du test : 0,065. Source : `results/05_calibration_table.csv`. Figures : `results/05_fiabilite.png`, `results/05_cout.png`.*

- **Le modèle brut surestime l'illicite** (probabilité moyenne 0,116 pour une prévalence de 0,065) : dans le décile le plus confiant, il prédit ≈ 0,83 pour ≈ 0,41 observé. C'est l'effet attendu de la perte pondérée.
- **La température seule ne corrige pas ce défaut** : elle améliore l'ECE classique mais dégrade l'ECE sur l'illicite (0,069 → 0,079). Le problème est un décalage de niveau (prior), pas seulement une surconfiance ; l'ECE classique, dominée par la classe licite, le masque.
- **Platt est la meilleure méthode**, proche de l'oracle. Sa pente est plus faible sur le test que sur la validation (0,46 pour l'oracle contre 0,64) : le modèle devient plus surconfiant avec le temps, et la calibration doit être refaite périodiquement.
- **Décision par coût** : le seuil de Bayes sur la probabilité calibrée réduit le coût par rapport au seuil F1-max de 3 % (coûts égaux), 7 % (×5), 20 % (×10) et 34 % (×20), à moins de 5 % de l'oracle. Le seuil F1-max (0,909) est très conservateur : il manque 590 fraudes pour 493 détectées.
- **Sous attaque**, la probabilité calibrée moyenne des illicites baisse progressivement (0,43 → 0,31 à ε = 0,2), sans effondrement.

**Explications** (figures `results/05_importance_globale.png`, `results/05_suppression.png`, `results/05_graphe_explique.png`) :

- Les **features agrégées** portent 68 % de l'importance pour gradient × entrée et 49 % pour GNNExplainer sur le GNN, contre 26 % pour SHAP sur le Random Forest. Le GNN dépend davantage du voisinage pré-calculé, ce qui explique sa sensibilité à la dérive (5.1) et à une attaque sur ces features (5.3).
- Les deux méthodes sur le GNN s'accordent sur le rang (Spearman 0,81) ; SHAP sur le Random Forest s'en écarte (0,44 et 0,31), ce qui est attendu pour un autre modèle.
- **Fidélité** : supprimer les 20 features les mieux classées fait passer la probabilité moyenne des vrais positifs de 0,978 à 0,785 avec GNNExplainer, 0,898 avec gradient × entrée, 0,912 avec SHAP (autre modèle) et 0,970 au hasard. GNNExplainer est la méthode la plus fidèle au GNN.
- **Les faux positifs sont presque aussi confiants que les vrais** (probabilité calibrée 0,69 contre 0,75) : la confiance seule ne les distingue pas, d'où l'intérêt d'une revue guidée par l'explication. Les faux négatifs vivent dans des sous-graphes plus grands (≈ 641 nœuds contre ≈ 217) ; hypothèse non démontrée : ces fraudes sont noyées parmi de nombreux voisins licites.

**Contribution de T9.** Sans calibration, le score ne peut pas être lu comme une probabilité ni servir à un seuil par coût ; sans explication, un analyste ne peut pas justifier une alerte. L'étape montre aussi que la méthode de calibration standard (température) ne suffit pas avec une perte pondérée.

### 5.6 Peut-on alléger le modèle ? (T12)

| Variante | Taille | Latence (graphe complet) | Δ PR-AUC | Δ F1 |
| --- | --- | --- | --- | --- |
| FP32 | 216 Ko | 2 354 ms | – | – |
| INT8 poids seuls (simulé) | 56 Ko (théorique) | – | +0,000 | −0,001 |
| INT8 dynamique (par canal) | 68 Ko | 2 424 ms | **−0,423** | −0,479 |
| FP32, entrées écrêtées (contrôle) | 217 Ko | 2 528 ms | −0,001 | −0,013 |
| **INT8 dynamique + entrées écrêtées** | **69 Ko** | 2 542 ms | −0,022 ± 0,021 | −0,041 ± 0,045 |

*3 graines, seuil FP32 conservé. Source : `results/06_efficience.csv`, `results/06_delta_vs_fp32.csv`. Figures : `results/06_efficience.png`, `results/06_robustesse.png`.*

- **La quantification naïve détruit le modèle** (PR-AUC 0,51 → 0,09), alors que quantifier les poids seuls ne change rien : ce sont les **activations** qui coûtent. Une valeur d'entrée atteint 1 799 écarts-types ; le pas INT8 vaut alors 5 écarts-types et presque toutes les entrées sont arrondies à zéro.
- **L'écrêtage des entrées** à ±13,5 ramène le pas à 0,1 écart-type. Le contrôle FP32 écrêté ne perd rien, et l'INT8 écrêté retrouve la performance du FP32 à 0,022 près, dans le bruit entre graines.
- **Taille ×3,15, aucun gain de latence** (×0,93) : seules 18 % du temps d'inférence sont passés dans les couches linéaires ; la propagation sur les arêtes (produit creux) reste en flottants et domine.
- **Les décisions changent** : au seuil FP32, le rappel passe de 0,45 à 0,56 et la précision de 0,65 à 0,45 ; 122 illicites changent de décision. Un modèle quantifié doit être recalibré et son seuil réajusté.
- **Robustesse préservée, pas améliorée** : rapportée à la PR-AUC sans attaque, la PR-AUC à ε = 0,2 vaut 0,71 pour l'INT8 écrêté comme pour le FP32 écrêté (0,76 pour le FP32 brut). L'attaque est transférée depuis le FP32 (le modèle INT8 n'a pas de gradient).

**Contribution de T12.** Sans cette étape, on supposerait que l'INT8 est sans risque ; elle montre que la quantification dynamique échoue silencieusement sur ces données sans écrêtage, et que, pour un modèle de cette taille, le gain se limite à la taille.

### 5.7 Tableau d'ablation (synthèse)

| Id | Modèle | F1 | PR-AUC | Rappel à ε = 0,2 | ECE illicite | Taille | Latence | Remarque |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0 | Random Forest | 0,785 ± 0,013 | 0,782 ± 0,002 | – | – | – | – | baseline sans graphe |
| M1 | GCN centralisé | 0,549 ± 0,010 | 0,511 ± 0,017 | 0,134 ± 0,024 | – | 216 Ko | 2 354 ms | apport du graphe |
| M2 | GCN fédéré | 0,325 ± 0,045 | 0,275 ± 0,055 | 0,082 ± 0,024 | – | 216 Ko | 2 354 ms | coût de la confidentialité |
| M3 | Fédéré + AT | 0,323 ± 0,035 | 0,272 ± 0,073 | 0,176 ± 0,044 | – | 216 Ko | 2 354 ms | gain de robustesse |
| M3' | Centralisé + AT | 0,525 ± 0,020 | 0,500 ± 0,026 | 0,304 ± 0,021 | 0,069 ± 0,004 | 216 Ko | 2 354 ms | base des étapes 5 et 6 |
| M4 | + EWC (λ = 100) | – | 0,682 ± 0,024 * | – | – | – | – | * protocole A–D, non comparable |
| M5 | M3' + Platt | 0,525 ± 0,020 | 0,500 ± 0,026 | 0,304 ± 0,021 | **0,020 ± 0,002** | 216 Ko | 2 354 ms | fiabilité des scores |
| M6 | M5 en INT8 écrêté | 0,485 ± 0,052 | 0,487 ± 0,035 | 0,449 † | – | **69 Ko** | 2 542 ms | déploiement léger |

*Source : `results/07_tableau_ablation.csv`. Figure : `results/07_synthese.png`. † Attaque transférée depuis le FP32, une graine ; ce rappel plus élevé vient surtout du décalage de seuil (section 5.6), pas d'une robustesse accrue.*

**Lecture.** La taille et la latence ne dépendent que de l'architecture (tous les GCN FP32 sont identiques). Les étapes 5 et 6 dérivent du modèle centralisé durci (M3'), et non du fédéré (M3) comme le suggère le guide : M3' est nettement meilleur, et la calibration comme la quantification ne dépendent pas du mode d'entraînement. M4 n'est pas comparable aux autres lignes (autre découpage, autre test).

| Mécanisme | Bénéfice mesuré | Coût mesuré |
| --- | --- | --- |
| Fédération | collaboration sans partage ; +0,07 de PR-AUC face au local seul | −0,236 ± 0,042 de PR-AUC face au centralisé |
| Adversarial training | +0,064 de rappel à ε = 0,1 (+0,17 à ε = 0,2) | −0,011 de PR-AUC, temps ×2,5 |
| EWC | oubli 0,134 → 0,104 (non démontré) | aucune perte de plasticité à λ = 100 |
| Calibration (Platt) | ECE illicite ÷3,5, Brier 0,065 → 0,043 | aucun (le classement est inchangé) |
| Quantification INT8 | taille ÷3,15 | aucun gain de latence ; −0,022 de PR-AUC ; seuil à réajuster |

---

## 6. Discussion et limites

### 6.1 Ce que montre l'ensemble

1. **Le meilleur détecteur n'est pas un GNN.** Sur Elliptic, le Random Forest l'emporte nettement. Nous avons construit le pipeline sur un GCN parce qu'il se fédère, s'attaque par gradient, se régularise par EWC et se quantifie ; la question étudiée est le coût de chaque contrainte, pas la meilleure performance absolue.
2. **La confidentialité est la contrainte la plus chère**, et elle ne s'explique pas par les arêtes coupées. Une piste pour la réduire : des méthodes fédérées adaptées au non-IID, ou une partition des nœuds par communautés.
3. **La robustesse est presque gratuite** et se combine sans interaction avec la fédération : c'est le mécanisme dont nous recommandons le plus clairement l'adoption.
4. **Les mécanismes interagissent parfois** : l'AT augmente l'oubli en continu, que EWC compense ; la quantification change le seuil optimal, qu'il faut recalibrer. Un système qui empile ces mécanismes doit les évaluer ensemble.

### 6.2 Modèle recommandé selon le contexte

- **Sans contrainte de confidentialité** : GCN centralisé + AT + calibration de Platt, en FP32, avec un seuil choisi par coût ; si le risque d'attaque est faible, le Random Forest reste préférable.
- **Confidentialité imposée** : GCN fédéré + AT, en acceptant ≈ 0,23 de PR-AUC en moins.
- **Dans le temps** : réentraînement périodique avec EWC si les données passées ne peuvent pas être conservées, avec replay sinon, et recalibration à chaque mise à jour.
- **INT8** : seulement si le matériel l'impose, avec écrêtage, recalibration et réajustement du seuil.

### 6.3 Limites

- **Choix du modèle avec connaissance du test** (section 3.3) et validation peu représentative du test (prévalence 16,8 % contre 6,5 %, dérive des features agrégées).
- **Fuite possible dans les splits d'Elliptic** (section 3.4) [À VÉRIFIER].
- **Fédéré simulé** : pas de réseau ni de communication réelle, sélection du meilleur tour sur une validation côté serveur, partition aléatoire des nœuds, arrêt anticipé peut-être trop précoce en non-IID, aucune confidentialité différentielle.
- **Modèle de menace hypothétique** : features anonymisées, perturbation libre dans une boîte sans contrainte de réalisme, pas d'attaque sur la structure du graphe, seuil du défenseur fixé sans attaque, robustesse empirique et non certifiée.
- **Apprentissage continu** : périodes courtes, période D avec 55 illicites d'entraînement et 22 de validation, Fisher estimée sur 300 nœuds, un seul découpage testé.
- **Explications** : features anonymisées, donc aucune interprétation métier ; GNNExplainer stochastique ; SHAP porte sur un autre modèle.
- **Quantification** post-entraînement seulement ; latence mesurée sur Colab (seuls les rapports sont comparables) ; robustesse évaluée par transfert.
- **Reproductibilité** : 3 à 5 graines, et GPU non strictement déterministe (la troisième décimale varie d'une exécution à l'autre). Un écart inférieur à l'écart-type entre graines n'est pas démontré.

---

## 7. Conclusion et perspectives

Nous avons construit un pipeline unique de détection de fraude sur le graphe Elliptic, et mesuré l'apport et le coût de cinq mécanismes sur un protocole commun. Le GNN n'y bat pas un Random Forest, mais il permet d'étudier ces mécanismes ensemble. La fédération coûte cher (−0,24 de PR-AUC) tout en restant préférable à l'isolement ; l'entraînement adversarial offre une robustesse nettement meilleure pour un coût négligeable ; EWC limite l'oubli dans le sens attendu ; la calibration de Platt rend les scores fiables et permet une décision par coût ; la quantification INT8 allège le modèle à condition d'écrêter ses entrées, sans l'accélérer.

**Perspectives.**

- confidentialité différentielle formelle (bruit sur les mises à jour fédérées et courbe confidentialité/performance) ;
- EWC dans la boucle fédérée (Fisher calculée par chaque banque, moyennée par le serveur) ;
- attaques sur la structure du graphe (ajout ou retrait d'arêtes) ;
- GNN temporels, pour traiter la dérive directement ;
- second jeu de données (IEEE-CIS) pour tester la généralité des conclusions ;
- réévaluation sur des splits corrigés si la fuite d'Elliptic est confirmée.

---

## Références

1. M. Weber et al., *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*, KDD Workshop on Anomaly Detection in Finance, 2019 (arXiv:1908.02591).
2. T. N. Kipf, M. Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017.
3. P. Veličković et al., *Graph Attention Networks*, ICLR 2018.
4. B. McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, AISTATS 2017.
5. I. Goodfellow, J. Shlens, C. Szegedy, *Explaining and Harnessing Adversarial Examples*, ICLR 2015.
6. A. Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018.
7. J. Kirkpatrick et al., *Overcoming Catastrophic Forgetting in Neural Networks*, PNAS 2017.
8. C. Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.
9. J. Platt, *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods*, 1999.
10. R. Ying et al., *GNNExplainer: Generating Explanations for Graph Neural Networks*, NeurIPS 2019.
11. S. Lundberg, S.-I. Lee, *A Unified Approach to Interpreting Model Predictions*, NeurIPS 2017.
12. *The Enemy of Reproducibility: What's Inside the Elliptic Bitcoin Dataset*, DFRWS USA 2026 [À COMPLÉTER : auteurs].
13. Elliptic Data Set, https://www.kaggle.com/datasets/ellipticco/elliptic-data-set

---

## Annexe : reproduire les résultats

Code et notebooks : dépôt `fraud-graph-fedgnn`. Exécuter les notebooks 00 à 07 dans l'ordre sur Google Colab (voir le README pour les versions et les temps d'exécution). Chaque notebook écrit ses métriques dans `results/` et en garde une copie sur Google Drive.
