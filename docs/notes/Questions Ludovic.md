

- mCRE ou Equilibrium Gap ? 
	- Equilibrium Gap est une variante de la VFM avec un champ virtuel fixé. EUCLID utilise l'EG
	- Si les données sont peu bruitées ==> EG direct
	- Si les données ont des comportements complexes (plasticité, ...) ==> Probablement mCRE, semble compliqué avec EG
	- Si les données sont bruitées ==> probablement mCRE
	- Pb de la mCRE : LENT

## BVP

- Si je veux définir des RVE dans un essai Synchrotron par ex, comment faire ?
	- Problème montré par Antoine : si les 6 faces sont en Dirichlet, le champ de déformation est entièrement déterminé par les BC. Donc, aucune loi matériau nécessaire ==> Impossible d'apprendre.
- Comment est trouvé le champ de déformation $\hat{v}$ ? Le champ dual du champ SA $\hat{\sigma}$ ? En Mcre
	- $\hat{v}$ est la solution en déplacement au problème FEM. $\hat{u}$ est une solution optimale entre le déplacement FEM et les données expérimentales. L'écart entre les deux donne la mCRE
	- En FFT ?



# Hyperparamètres

## Fonction coût

- Tu mentionnes que la fonction coût globale de mCRE n'est pas vraiment convexe, d'où l'échec des algorithmes Newton, LBFGS, etc. Sais-tu s'il existe un moyen de construire des fonctions coût convexes (comme en EF ?) ? 
	- Non répondu aussi
- Dans l'article "mCRE-based parameter identification from full-field measurements", tu (Ludovic Chamoin) dis que minimiser la distance de Mahalanobis est optimal. Mais Hild et Roux  [@rouxOptimalProcedureIdentification2020] disent que c'est le cas si les paramètres de la loi matériau sont connus... qu'est-ce que je comprends pas ?
	- A demander à Chamoin
- Adimensionnaliser toutes les équations à l’aide de grandeurs caractéristiques pour que les valeurs des fonctions adimensionnalisées (et leurs dérivées) soient du même ordre de grandeur. C’est particulièrement utile en multiphysique, peut-être pour nous aussi ?

# Modèle

- Est-ce que tu utilises le modèle de "neural integration" pour le calcul des paramètres history-dependent ? qui visiblement permet de s'affranchir d'un calcul incrémental ? Pourquoi ne pas l'utiliser pour le modèle général ?
	- Non, visiblement il ne le connait pas trop. et rien à voir avec neural integration c'est juste que les variables de dissipation sont des dérivées temporelles
- Que penses-tu des "spike slabs" pour apprendre la parcimonie dans l'approche bayésienne ? 
#### Variables internes

- Est-ce que tu as essayé de développer un modèle de variables internes qui s'interface automatiquement avec le mCRE ? (Idée : avoir les variables internes des modèles "classiques" ($\varepsilon^p, p, ...$) et ajouter les variables internes issues de la POD/AE). tu dis que c'est difficile
	- Pas posé la question, demander à Chamoin.

#### Structure 

- Pourquoi définir les biais dans la limite de validité ? Est-ce que, lors de l'initialisation du réseau de neurones, le domaine de validité est beaucoup plus grand ? Est-ce que fixer les biais impose d'avoir une seule classe de fonctions d'interpolation, comme chaque région de l'espace est définie par une fonction ? Est-ce qu'avoir des biais fixes ne limite pas la localisation ? J'ai l'impression que les biais agissent comme les noeuds d'un maillage.
	- Permet d'avoir une fonction au bon endroit, et d'avoir quelque chose qui mappe correctement le domaine de validité. Oui, l'initialisation est faite avec un domaine de validité bcp plus grand. Oui aussi, ça limite la localisation et l'analogie est bonne.
	- Concernant les classes de fns d'interpolation, à demander à Chamoin.


## Maths / Thermo

#### Legendre 

- Pourquoi Legendre $$f^*(y) = f(x) - xy$$Mais Legendre-Fenchel $$f^*(y) = sup_{x} \{xy - f(x)\}$$
- Quand on construit un modèle standard généralisé, est-il intéressant de le fomuler avec le pseudo potentiel $\varphi(A^d)$ puis de chercher le dual $\varphi^*(\dot{z})$ qui est convexe ? ou on s'en fiche ?

#### Non-unicité $\psi$

- Dans ladevèze chamoin 2024, transformation (X, Y) => (Z, Z)
	- Est-ce utile ?
	- La transformation est-elle indépendante de la géométrie ou des conditions ? Sinon, pas d’extrapolation possible et c’est un peu inutile non ?
	- Les variables internes ont-elles un sens ?
#### Dissipation

- Dans la description $Aa \geq 0$ , est-ce que chaque composant doit être dissipatif ou on peut avoir de la dissipation localement négative mais globalement positive ?

#### Tenseurs et Cosserat

- La non-symétrie des tenseurs (F, P) est-elle due à l’expression dans deux bases différentes ? Est-ce que la condition $PF^T = FP^T$ est facile à imposer sans invariants ?
- Comment garantir la cohérence de l’énergie dans le cas général avec σ non symétrique ? Dans ce cas $PF^T \neq FP^T$ c'est ça ? et puis quelle sont les conditions pour une énergie physique ?
- Est-ce que ψ(F) respecte le continuum de Cosserat ? comme $\sigma$ n'est pas symétrique
- Est-ce que, si apprentissage non supervisé, $\psi(F)$ permet d’apprendre des fonctions complexes comme Cosserat ? où ça risque d’overfit ?
## Quasiconvexité, polyconvexité

- Est-ce que tu connais des modèles quasiconvexes ? Pour joe, travaille avec Kostas danas sur les matériaux magnétomécaniques
- Est-ce que tu connais des invariants  de $F, C$ convexes dans $F$ mis à part la trace ? idem pour $\varepsilon$ 
- Pourquoi trois invariants isotropes alors qu’il y a deux coefficients de Lamé ? Prennent en compte le coefficient de Poisson ν ?

#### Ellipticité

- Lien avec la coercivité ?
- Est-ce que conditions globales impliquent ellipticité ? comme la polyconvexité
- Si ellipticité => C définie positive, est-ce que ça n’implique pas une forme de convexité ou de polyconvexité ?