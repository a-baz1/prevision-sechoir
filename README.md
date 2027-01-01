# Prévoir la température d'un séchoir

[English version](README.en.md)

Peut-on prévoir la température d'un séchoir plusieurs pas à l'avance, à partir de ses mesures passées et de ses commandes ? Ce projet compare un réseau de neurones, un modèle linéaire et deux références naïves sur deux jeux de données publics, puis sert le meilleur modèle derrière une API.

**Résultat principal :** sur le montage de laboratoire, ajouter la tension de chauffe aux entrées du modèle linéaire fait passer le R² de la prévision longue de -0,06 à 0,98. Le réseau de neurones ne fait pas mieux. Sur le séchoir industriel, aucun modèle testé n'est assez fiable pour une prévision longue.

![Prévision sur le montage de laboratoire](results/prevision_96-006.png)

## Point de départ

Le projet reprend mon notebook de cours : un réseau de neurones qui ne voyait que la température passée. Sa prévision longue était mauvaise, avec un R² de -2,63 sur le séchoir industriel et de -0,18 sur le montage de laboratoire. Un R² négatif veut dire que le modèle fait pire que la moyenne de la période de test.

J'ai corrigé trois points :

- **Références naïves.** Sans elles, un bon score à un pas ne prouve rien : la température change peu d'une mesure à l'autre.
- **Normalisation.** Elle était calculée sur toute la série, test compris. Elle l'est maintenant sur l'apprentissage seul.
- **Entrées.** Les fichiers contiennent aussi les commandes du procédé, que le notebook ignorait.

Le code a été réécrit avec l'aide de Claude (Anthropic).

## Résultats

RMSE sur la période de test (les 30 % de fin), dans l'unité du fichier : plus c'est bas, mieux c'est. « Prévision longue » signifie que le modèle part de la coupure et déroule toute la période de test sans revoir une seule mesure.

**Montage de laboratoire (96-006)**

| Modèle | 1 pas | 10 pas | 30 pas | Prévision longue | R² prévision longue |
|---|---:|---:|---:|---:|---:|
| Dernière valeur | 0,198 | 0,924 | 1,078 | 0,772 | -0,05 |
| Moyenne | 0,787 | 0,799 | 0,792 | 0,776 | -0,06 |
| Linéaire | 0,110 | 0,766 | 0,794 | 0,775 | -0,06 |
| MLP | 0,106 | 1,043 | 1,094 | 1,034 | -0,92 |
| Linéaire + commandes | 0,040 | 0,080 | 0,098 | 0,098 | 0,98 |
| MLP + commandes | 0,042 | 0,095 | 0,098 | 0,097 | 0,98 |

**Séchoir industriel (96-016)**

| Modèle | 1 pas | 10 pas | 30 pas | Prévision longue | R² prévision longue |
|---|---:|---:|---:|---:|---:|
| Dernière valeur | 0,186 | 1,494 | 2,475 | 3,531 | -1,74 |
| Moyenne | 7,319 | 7,388 | 7,369 | 7,252 | -10,58 |
| Linéaire | 0,173 | 1,375 | 2,408 | 3,979 | -2,48 |
| MLP | 0,300 | 3,658 | 4,781 | 2,963 | -1,17 |
| Linéaire + commandes | 0,211 | 1,211 | 2,110 | 2,877 | -0,82 |
| MLP + commandes | 1,872 | 3,986 | 4,390 | 4,527 | -3,60 |

Le réseau de neurones dépend de son initialisation : ses scores sont la moyenne de 5 entraînements. Tous les écarts-types sont dans [scores.csv](results/scores.csv).

**Montage de laboratoire (96-006).** Sans la tension de chauffe, les modèles retombent vers une valeur moyenne : rien dans la température passée n'annonce le prochain changement de commande. Avec elle, ils suivent la mesure sur les 300 pas.

**Séchoir industriel (96-016).** À un pas, le modèle linéaire avec commandes fait moins bien que « même valeur qu'avant » (0,211 contre 0,186). Il devient le meilleur à 10 et 30 pas, mais son R² en prévision longue reste négatif (-0,82). Une explication probable est que 46 % des températures du test dépassent le maximum vu pendant l'apprentissage : le modèle doit extrapoler.

![Prévision sur le séchoir industriel](results/prevision_96-016.png)

## Méthode

1. Coupure chronologique : 70 % pour apprendre, 30 % pour tester.
2. Le modèle reçoit une fenêtre des dernières valeurs et prédit la suivante. La taille de la fenêtre (5, 10 ou 20) est choisie sur la fin de l'apprentissage, jamais sur le test.
3. Pour prévoir plus loin, chaque prédiction est réinjectée dans la fenêtre.
4. **Hypothèse forte :** les commandes futures sont connues. C'est réaliste pour une consigne décidée à l'avance. Ça l'est moins pour le débit de matière du séchoir industriel, qui varie sans cesse.

## Limites

- Une seule coupure apprentissage/test par jeu, sur 867 et 1 000 mesures.
- Le réseau garde l'architecture du notebook (64 et 32 neurones). Je n'ai pas cherché à l'optimiser, donc rien ne dit qu'un réseau mieux réglé échouerait aussi.
- Certains entraînements du réseau s'arrêtent à la limite de 2 000 itérations avant d'avoir convergé.
- Le modèle servi vient d'un montage de laboratoire, pas d'un séchoir de production.

## Lancer le projet

Python 3.13.

```bash
pip install -r requirements-dev.txt
python -m sechoir.download    # récupère les données
python -m sechoir.evaluate    # recalcule les scores et les figures
python -m sechoir.train       # entraîne le modèle servi par l'API
python -m pytest
```

L'API, avec ou sans Docker :

```bash
uvicorn sechoir.api:app
docker build -t sechoir . && docker run -p 8000:8000 sechoir
```

La documentation interactive est sur http://localhost:8000/docs. `POST /predict` attend au moins 20 températures passées, les commandes correspondantes et celles prévues, et l'horizon voulu.

À chaque push, GitHub Actions vérifie le style, lance les tests, construit l'image Docker et contrôle que l'API démarre.

## Données

De Moor B.L.R. (ed.), *DaISy: Database for the Identification of Systems*, Department of Electrical Engineering, ESAT/STADIUS, KU Leuven, Belgium, URL : http://homes.esat.kuleuven.be/~smc/daisy/, consulté le 22 décembre 2026. Jeux utilisés :

- *Data from an industrial dryer (supplied by Cambridge Control Ltd)*, section Process Industry Systems, code 96-016. Une mesure toutes les 10 secondes.
- *Data of a laboratory setup acting like a hair dryer*, section Mechanical Systems, code 96-006.

DaISy demande d'être cité et n'indique pas de licence de redistribution. Les fichiers ne sont donc pas copiés dans ce dépôt.

## Licence

Code dans le domaine public ([Unlicense](LICENSE)). Cela ne couvre pas les données DaISy, qui ne sont pas incluses.
