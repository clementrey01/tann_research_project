
# Initialisation

- Que penses-tu de coupler EUCLID à un réseau de neurones ? ou sinon comment faire pour faire un modèle avec EUCLID "inclus" dedans ?
- Comment est trouvé le champ de déformation $\hat{v}$ ? Le champ dual du champ SA $\hat{\sigma}$ 

# Hyperparamètres

## Fonction coût
- Que veux-tu dire par "$\alpha$ aurait pu etre un multiplicateur de Lagrange" ? $\alpha$ étant le coefficient devant $\mathcal{L}_{data}$ (Morozov). Cela permettrait de trouver directement sa valeur ? 
- Est-ce que régler automatiquement $\alpha$ pour faire converger rapidement "quoi qu'il arrive" permet vraiment de réduire le temps de calcul ?Tu disais que ça prend trop de temps lors de calculs lourds.
- Tu mentionnes que la fonction coût globale de mCRE n'est pas vraiment convexe, d'où l'échec des algorithmes Newton, LBFGS, etc. Sais-tu s'il existe un moyen de construire des fonctions coût convexes (comme en EF ?) ? 
- Dans l'article "mCRE-based parameter identification from full-field measurements", tu (Ludovic Chamoin) dis que minimiser la distance de Mahalanobis est optimal. Mais Hild et Roux  [@rouxOptimalProcedureIdentification2020] disent que c'est le cas si les paramètres de la loi matériau sont connus... qu'est-ce que je comprends pas ?

## Nombre estimé d'itérations

- Comment est calculé le nombre estimé d'itérations ? page 73. Avant de lancer la procédure d'optimisation
## Learning rate

- Comment est trouvé la valeur initiale du learning rate ? par la valeur finale du lr lors du fit de la distribution prior (modèle initial) ? Ou autre chose ?
- Pourquoi multiplier et diviser le learning rate par 100 ? c'est pas source d'instabilités ?ya pas des optimiseurs qui le font déjà comme Adam ? En plus, chez EUCLID ils multiplient et divisent par 2/3

## Coefficient de la softplus

- Tu dis qu'on peut imposer la valeur de $\beta$ (coef de Softplus) par rapport à des conditions sur la valeur de la dérivée. On voit aussi que plus le nb de neurones est grand, plus une ReLU est avantagée. Est-ce que tu connais des papiers (ou tes propres recherches) qui théorisent un lien entre la proximité avec ReLU et l'efficacité ? pour la première ou la seconde dérivée ?

# Modèle

- Est-ce que tu utilises le modèle de "neural integration" pour le calcul des paramètres history-dependent ? qui visiblement permet de s'affranchir d'un calcul incrémental ? Pourquoi ne pas l'utiliser pour le modèle général ?
- Est-ce que tu as pensé à intégrer les incertitudes bayésiennes ou c'est superflu ? genre la mCRE bayésienne de Chamoin. Ou alors c'est la même chose et j'ai pas compris (je pense oui)

#### Variables internes

- Est-ce que tu as essayé de développer un modèle de variables internes qui s'interface automatiquement avec le mCRE ? (Idée : avoir les variables internes des modèles "classiques" ($\varepsilon^p, p, ...$) et ajouter les variables internes issues de la POD/AE). tu dis que c'est difficile

#### Structure 

- As-tu pensé aux réseaux polyconvexes ? pourquoi tu ne l'as pas fait ? C'est pas mieux d'apprendre des invariants indépendants ? Pourquoi ne pas avoir utilisé la décomposition polaire de Desmorat/Loiseau ? Pourquoi ne pas avoir introduit de symétries matériau ?
- Que penses-tu des CANN d'Ellen Kuhl où ils créent leur propre structure de réseau de neurones avec leur propre base de fonctions ?
- As-tu lu l'articles Can KAN CANN de Thakolkarran ? J'ai l'impression que c'est juste des softplus paramétrables glorifiées, tu en penses quoi ?
- Pourquoi définir les biais dans la limite de validité ? Est-ce que, lors de l'initialisation du réseau de neurones, le domaine de validité est beaucoup plus grand ? Est-ce que fixer les biais impose d'avoir une seule classe de fonctions d'interpolation, comme chaque région de l'espace est définie par une fonction ? Est-ce qu'avoir des biais fixes ne limite pas la localisation ? J'ai l'impression que les biais agissent comme les noeuds d'un maillage.

#### Assimilation séquentielle de données

Est-ce que tu penses que ce serait utile pour la prédiction de modèle, avec des données qui évoluent dans le temps même si l'environnement est contrôlé et qu'on a toutes les données temporelles ? 

# Validation

## Modèle

- Pourquoi tester des modèles avec le même nombre de paramètres et non le même temps d'exécution ? par souci de convergence ? ou de trouver quelque chose d'objectif ?
- Pourquoi tester les modèles avec les mêmes hyperparamètres ? Peut-être que selon les paramètres un modèle performe mieux.
- Tu dis (p. 101) : le gradient vaut 0 pour un poids dont le biais associé est loin de la base de données d'entraînement. Je comprends pour un biais négatif (softplus' ~ 0) mais positif ? softplus' ~ 1 pas 0 (tu l'as marqué d'ailleurs).
