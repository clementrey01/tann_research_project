
# Initialisation

- Que penses-tu de coupler EUCLID à un réseau de neurones ? ou sinon comment faire pour faire un modèle avec EUCLID "inclus" dedans ?
- Comment est trouvé le champ de déformation $\hat{v}$ ?

# Hyperparamètres

## Fonction coût
- Que veux-tu dire par "$\alpha$ aurait pu etre un multiplicateur de Lagrange" ? $\alpha$ étant le coefficient devant $\mathcal{L}_{data}$ (Morozov). Permettrait de trouver directement sa valeur ?
- Est-ce que régler automatiquement $\alpha$ pour faire converger rapidement "quoi qu'il arrive" permet vraiment de réduire le temps de calcul ?Tu disais que ça prend trop de temps lors de calculs lourds.
- La fonction coût globale est-elle convexe ? Sinon sais-tu s'il existe un moyen de construire des fonctions coût convexes (comme en EF ?) 

## Nombre estimé d'itérations

- Comment est calculé le nombre estimé d'itérations ? page 73
## Learning rate

- Comment est trouvé la valeur initiale du learning rate ? par le fit du prior ? ou autre chose ?
- Pourquoi multiplier et diviser le learning rate par 100 ? c'est pas source d'instabilités ?ya pas des optimiseurs qui le font déjà comme Adam ?

## Coefficient de la softplus

- Tu dis qu'on peut imposer la valeur de $\beta$ (coef de Softplus) par rapport à des conditions sur la valeur de la dérivée. Est-ce que tu connais des papiers (ou tes propres recherches) qui théorisent un lien entre la proximité avec ReLU et l'efficacité ? pour la première ou la seconde dérivée ?

# Modèle

- Est-ce que tu utilises le modèle de "neural integration" pour le calcul des paramètres history-dependent ? qui visiblement permet de s'affranchir d'un calcul incrémental ?
- Est-ce que tu as pensé à intégrer les incertitudes bayésiennes ou c'est superflu ?

#### Variables internes

- Est-ce que tu as essayé de développer un modèle de variables internes qui s'interface automatiquement avec le mCRE ? (Idée : avoir les variables internes des modèles "classiques" ($\varepsilon^p, p, ...$) et ajouter les variables internes issues de la POD). tu dis que c'est difficile
- Souvent, les modèles définissent x "variables internes", voire utilisent la POD / AE sur le champ de déformation pour en déduire les ISV. Ensuite, une loi d'évolution/potentiel de dissipation sont exprimées. Mais comment peut-on savoir que c'est effectivement des variables dissipatives

#### Structure 

- As-tu pensé aux réseaux polyconvexes ? pourquoi tu ne l'as pas fait ? C'est pas mieux d'apprendre des invariants indépendants ?
- Pourquoi développer des ICNN avec une couche et pas juste créer ta propre base de fonctions ? comme Ellen Kuhn par exemple, utiliser une somme de softplus, B-splines convexes etc
- Pourquoi définir les biais dans la limite de validité ? le point des réseaux de neurones contraints thermodynamiquement étant d'extrapoler sur quelque chose de physique, n'est-ce pas contradictoire ? Est-ce que fixer les biais impose d'avoir une seule classe de fonctions d'interpolation ? (chaque région de l'espace est définie par une fonction). Est-ce que ça ne limite pas la localisation ?

#### Assimilation séquentielle de données

Est-ce que tu penses que ce serait utile pour la prédiction de modèle, avec des données qui évoluent dans le temps même si l'environnement est contrôlé ?

# Validation

## Modèle

- Pourquoi tester des modèles avec le même nombre de paramètres et non le même temps d'exécution ? par souci de convergence ? ou de trouver quelque chose d'objectif ?
- Pourquoi tester les modèles avec les mêmes hyperparamètres ? Peut-être que selon les paramètres un modèle performe mieux.
- Tu dis (p. 101) : le gradient vaut 0 pour un poids dont le biais associé est loin de la base de données d'entraînement. Je comprends pour un biais négatif (softplus' ~ 0) mais positif ? softplus' ~ 1 pas 0 (tu l'as marqué d'ailleurs).
