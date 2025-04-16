# Objectifs

- [ ] **Utiliser l'IA pour générer efficacement une microstructure jumelle**
- [ ] **Utiliser l'IA pour calculer automatiquement le comportement mécanique**


# À faire

### Apprendre l'IA

- [ ] Aprendre fonction $f(x)=ax^2$ avec simple ANN (fonction cout avec ça) (a cst)
- [ ] Avec autograd, trouver $\frac{df}{dx} = 2ax$
- [ ] Ensuite, utiliser seulement la dérivée $\frac{df}{dx}$ dans la fonction de coût (on ne peut pas tout le temps accéder à l'énergie, on est souvent limité à $\partial f$ 
- [ ] Puis ajouter du bruit entre autres (bruit gaussien, tel que $y = f(x) + \mathcal{N}(0, \sigma)$ 
- [ ] Ensuite, calculer la dérivée seconde $\frac{d^2 f}{dx^2}$ pour retrouver le module d'Young $\mathbb{C}$ 
- [ ] Ensuite, essayer avec les ANNs convexes (voir [@flaschelConvexNeuralNetworks2025]) les TANNs (adapter [@masiEvolutionTANNIdentification2023] ou [@piunnoPODTANNApproachMultiscale2025] ou masi 2024) ==> Discuter de la formulation en Generalized standard materials (utilisée pour Euclid et GSMN, pas pour TANNs)
- [ ] Passer en 2D, 3D, et faire la suite (ci-dessous)

### Interfacer avec la FFT

- [ ] Voir les articles de poroélasicité par ML (Kondo Dormieux Ulm poroelasticity)
- [ ] Faire un calcul FFT avec bloc homogène, entraîner le modèle TANN pour vérifier qu'il correspond au modèle
- [ ] Ensuite tester avec cercles de différentes tailles
- [ ] Vérifier la valeur de $\sigma$ (bruit) en fonction de la technologie expérimentale utilisée (DIC, etc) [@masiThermodynamicsbasedArtificialNeural2021a]
- [ ] Regarder le denoising, pour voir si on ne peut pas débruiter le signal avant de le passer dans l'IA (temporal Savitzky-Golay denoising [@flaschelAutomatedDiscoveryGeneralized2023])
- [x] Finir le code de génération de microstructures
	- [x] Vérifier si les rayons suivent la bonne loi avec beaucoup d'essais (voir si min radius utile pour lognormal). Faire une jolie étude sérieuse
- [x] Se renseigner sur les différents codes de génération de microstructure
- [x] Voir s'il existe un code de DIC/DVC qui prend en compte la déformation réelle de la structure (flambage, etc)
- [ ] Travailler avec Amitex
	- [ ] Vérifier algo, comment marche la convergence, que font les fichiers std et mstd. Vérifier pertinence et convergence de l'algo.
	- [ ] Définir algo chargement aléatoire (script python -> XML puis script sh qui call python)
	- [ ] Vérifier que POD renvoie 6 vecteurs principaux (3 en 2D, 6 en 3D valeurs tenseur élastique).
	- [ ] **TRAVAILLER SUR NOMENCLATURE ET CONTENU DOSSIERS ESSAIS** : devrait contenir fichier métadata, vtk, algo, chargement, et fichiers std et mstd)
	- [ ] Créer script sh complet (génération - résultats) 
- [ ] Continuer biblio IA : 
	- [ ] se renseigner sur les IA convexes
	- [x] se renseigner sur les bases qui maximisent l'expressivité en minimisant le nb de paramètres

- [ ] Finir biblio génération de microstructure
	- [ ] Se renseigner sur les différents autoencodeurs
	- [ ] Se renseigner sur les GANNs, etc etc
	- [ ] **Se renseigner sur les modèles d'IA convexes**
	- [ ] Se renseigner sur l'apprentissage des stats par l'IA (faciliter la détermination des stats complexes)
	- [ ] Si détermination par calcul de microstructure, comment caractériser le comportement pour assurer une statistique du surrogate similaire à la statistique réelle ? Car problème inverse fortement non bijectif
- [ ] Faire biblio comportement mécanique
	- [ ] Modèles d'IA utilisés : TANN, DNN, etc etc


# Pistes de réflexion

## Génération de microstructure

- [ ] Apprendre la structure elle-même :
	- [ ] Apprentissage pixels par autoencodeurs
	- [ ] Peut-être autre méthode, à compléter
- [ ] Apprendre à calculer automatiquement les descripteurs statistiques
	- [ ] Permettre une description plus fine sans perdre du temps
- [ ] Obtenir les mêmes résultats à partir des descripteurs statistiques que l'optimisation stochastique
- [ ] Calculer directement le comportement mécanique et optimiser sur ça
	- [ ] Évite le calcul par optimisation stochastique ou par apprentissage de pixels
	- [ ] Prend directement en compte l'évolution de la microstructure par compression

## Calcul du comportement mécanique

- [ ] **Important** : Voir thèse Charles Paillet, calcul cpt méca à partir de la structure sans passer par le calcul des champs de déplacement (FFT/FEM). Ptet qu'il rend les TANNs inutiles ? surprenant, il doit y avoir un loup (ou pas). **Parler avec Alexandre**
- [ ] Générer le même comportement qu'une simulation classique mais avec l'IA
	- [ ] Apprendre POD ?
	- [ ] Passer directement de microstructure ==> comportement ?

