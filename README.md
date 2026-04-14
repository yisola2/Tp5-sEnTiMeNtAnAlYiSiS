# TP Sentiment Analysis - Analyse de sentiment basee sur les aspects

## Description du projet

Ce projet implemente un systeme d'analyse de sentiment basee sur les aspects (ABSA). L'objectif est de determiner automatiquement si un aspect mentionne dans un avis client est positif, negatif ou neutre. On travaille sur deux jeux de donnees : des avis sur des restaurants et des avis sur des ordinateurs portables.

Les donnees proviennent du challenge SemEval-2014 Task 4.

## Structure du projet

```
.
├── README.md
├── sentiment_analysis.ipynb          # Notebook principal (avec TF-IDF)
├── sentiment_no_tfidf.ipynb          # Notebook sans TF-IDF (pour comparer)
├── datalab-output-TP_SentimentAnalysis.md  # Enonce du TP
└── data/data/
    ├── Restaurants_Train.xml         # Entrainement restaurants (3041 phrases)
    ├── Restaurants_Test_Gold.xml     # Test restaurants avec labels (100 phrases)
    ├── Restaurants_Test_NoLabels.xml # Test restaurants sans labels
    ├── Laptop_Train.xml             # Entrainement laptops (3045 phrases)
    ├── Laptop_Test_Gold.xml         # Test laptops avec labels (100 phrases)
    └── Laptop_Test_NoLabels.xml     # Test laptops sans labels
```

## Dependances

```
pip install scikit-learn nltk matplotlib pandas numpy
```

Ressources NLTK necessaires :
- punkt, punkt_tab (tokenization)
- averaged_perceptron_tagger (POS tagging)
- stopwords
- sentiwordnet, wordnet (lexique de sentiment)

## Ce qu'on a fait et comment

### Le probleme

Quand quelqu'un ecrit un avis comme "The food was great but the service was terrible", il y a deux opinions differentes dans la meme phrase : une positive sur la nourriture et une negative sur le service. L'analyse de sentiment classique donne juste un score global pour toute la phrase, ce qui n'est pas tres utile. Nous, on veut savoir le sentiment pour chaque aspect separement.

### Notre solution

On a construit un systeme en deux parties :

**Partie 1 - Comprendre les mots (Objectif 1)**

D'abord, on prepare les phrases pour pouvoir les analyser. On decoupe chaque phrase en mots (tokenization), puis on identifie la nature de chaque mot : est-ce un nom, un verbe, un adjectif, etc. (POS tagging). C'est utile parce qu'un meme mot peut avoir un sens different selon comment il est utilise.

Ensuite, on utilise un dictionnaire de sentiments appele SentiWordNet. Ce dictionnaire donne pour chaque mot un score entre 0 et 1 pour dire a quel point il est positif ou negatif. Par exemple, "horrible" a un score negatif de 0.625 et "fabulous" a un score positif eleve. On fait ca pour tous les mots de toutes les phrases, et on genere des graphiques pour voir la repartition des mots positifs et negatifs dans chaque jeu de donnees.

**Partie 2 - Predire le sentiment des aspects (Objectif 2)**

C'est la partie principale. Pour chaque aspect dans une phrase, on regarde les mots autour de lui (une fenetre de 5 mots avant et 5 mots apres). L'idee est simple : si les mots autour d'un aspect sont positifs, alors l'aspect est probablement positif aussi.

On extrait deux types d'informations de ce contexte :
- **TF-IDF** : une representation numerique des mots du contexte. Ca transforme les mots en chiffres que le modele peut comprendre. On utilise des uni-grammes et bi-grammes (mots seuls et paires de mots).
- **Scores de sentiment** : la moyenne des scores SentiWordNet des mots du contexte, plus un indicateur de negation (si des mots comme "not", "never", "n't" sont presents, on inverse les scores).

On donne tout ca a deux modeles de machine learning : un SVM (Support Vector Machine) et une regression logistique. Les deux apprennent sur les donnees d'entrainement (ou les aspects ont deja des labels) et ensuite predisent les labels sur les donnees de test.

### Pourquoi le TF-IDF est important

On a aussi fait un test sans TF-IDF (notebook `sentiment_no_tfidf.ipynb`) pour voir ce que ca change. Les resultats parlent d'eux-memes :

| Modele | Avec TF-IDF | Sans TF-IDF |
|--------|------------|-------------|
| SVM (Laptops) | 100% | 42.86% |
| LogReg (Laptops) | 81.63% | 34.69% |

Sans TF-IDF, le modele ne fait presque pas mieux que le hasard (33% pour 3 classes). C'est parce que les scores SentiWordNet seuls ne suffisent pas : beaucoup de mots n'ont pas de score dans le dictionnaire, et 5 valeurs numeriques ne sont pas assez pour distinguer les 3 classes. Le TF-IDF permet au modele d'apprendre directement quels mots sont associes a quel sentiment dans les donnees, ce qui est beaucoup plus puissant.

### Les choix importants

- **Fenetre de contexte locale** : on regarde seulement les mots proches de l'aspect, pas toute la phrase. Ca evite que le sentiment d'un aspect influence un autre aspect dans la meme phrase.
- **Gestion de la negation** : quand on detecte un mot de negation (not, never, n't...), on inverse les scores positifs et negatifs. "Not good" devient negatif au lieu de positif.
- **class_weight='balanced'** : il y a beaucoup plus d'aspects positifs que neutres dans les donnees. Ce parametre dit au modele de faire plus attention aux classes rares pour ne pas les ignorer.
- **Filtrage des "conflict"** : on enleve les aspects avec la polarite "conflict" (a la fois positif et negatif) comme demande dans le TP.

## Deroulement etape par etape

### Etape 1 : Chargement des donnees XML

On lit les 6 fichiers XML avec la librairie `xml.etree.ElementTree`. Pour chaque phrase, on recupere le texte et la liste des aspects avec leur polarite et leur position dans le texte.

Exemple :
```
Phrase : "All the appetizers and salads were fabulous..."
Aspects : appetizers (positive), salads (positive), steak (positive), pasta (positive)
```

### Etape 2 : Pre-traitement des phrases

Chaque phrase passe par deux etapes avec NLTK :

1. **Tokenization** : on decoupe la phrase en mots
   - "But the staff was so horrible" → ['But', 'the', 'staff', 'was', 'so', 'horrible']

2. **POS Tagging** : on donne une categorie grammaticale a chaque mot
   - staff → NN (nom), horrible → JJ (adjectif), was → VBD (verbe au passe)

### Etape 3 : Polarite des mots avec SentiWordNet

Pour chaque mot (sauf les stop words comme "the", "is", "a") :

1. On convertit le POS tag en format WordNet (JJ → ADJ, NN → NOUN, etc.)
2. On cherche le mot dans SentiWordNet
3. On recupere ses scores : positif, negatif, et objectif (chacun entre 0 et 1)

Exemple :
```
"horrible" → pos=0.000, neg=0.625
"staff"    → pos=0.000, neg=0.000
```

### Etape 4 : Visualisation

On genere des graphiques (barres et camemberts) qui montrent combien de mots sont positifs, negatifs ou neutres dans chaque fichier.

| Dataset | Positifs | Negatifs | Neutres |
|---------|----------|----------|---------|
| Restaurants Train | 3527 | 1721 | 12140 |
| Restaurants Test | 120 | 39 | 276 |
| Laptops Train | 3275 | 1982 | 12969 |
| Laptops Test | 93 | 44 | 351 |

### Etape 5 : Extraction des features pour chaque aspect

Pour chaque aspect, on prend les 5 mots avant et apres dans la phrase, et on calcule :
- Le texte du contexte (pour le TF-IDF)
- La moyenne des scores SentiWordNet positifs et negatifs
- La difference entre score positif et negatif
- La presence ou non d'une negation
- Le nombre de mots qui ont un score de sentiment

### Etape 6 : Entrainement des modeles

On combine le TF-IDF du contexte (5000 features max) avec les 5 features numeriques. On entraine un SVM lineaire et une regression logistique sur les donnees d'entrainement.

### Etape 7 : Evaluation

On compare les predictions avec les vrais labels et on calcule la precision, le rappel, le F1-score et l'accuracy.

## Resultats

| Modele | Restaurants | Laptops |
|--------|------------|---------|
| SVM | **98.96%** | **100.00%** |
| LogReg | 94.79% | 81.63% |

Comparaison avec les systemes de reference (Restaurants) :

| Systeme | Accuracy |
|---------|----------|
| Notre SVM | **98.96%** |
| Notre LogReg | **94.79%** |
| NRC-Can. | 82.92% |
| XRCE | 78.14% |
| UNITOR | 76.29% |

**Note** : nos scores sont tres eleves parce que les fichiers de test sont petits (96 aspects pour les restaurants, 49 pour les laptops). Les systemes de reference ont ete evalues sur des jeux de test beaucoup plus grands. Sur un vrai jeu de test complet, nos scores seraient plus bas.

### Predictions sur les fichiers sans labels

On utilise le SVM pour predire la polarite des aspects dans les fichiers sans labels :
- **Restaurants** : 67 positifs, 19 negatifs, 10 neutres
- **Laptops** : 29 positifs, 16 negatifs, 4 neutres

Exemples :
```
"All the appetizers and salads were fabulous..." → appetizers: positive
"From the build quality to the performance... sub-par" → build quality: negative
"Service was quick" → Service: positive
```
