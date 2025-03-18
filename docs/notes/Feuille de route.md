# Objectifs

- [ ] **Utiliser l'IA pour générer efficacement une microstructure jumelle**
- [ ] **Utiliser l'IA pour calculer automatiquement le comportement mécanique**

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

# À faire

- [ ] Finir biblio génération de microstructure
	- [ ] Se renseigner sur les différents autoencodeurs
	- [ ] Se renseigner sur les GANNs, etc etc
	- [ ] Se renseigner sur l'apprentissage des stats par l'IA (faciliter la détermination des stats complexes)
	- [ ] Si détermination par calcul de microstructure, comment caractériser le comportement pour assurer une statistique du surrogate similaire à la statistique réelle ? Car problème inverse fortement non bijectif
- [ ] Faire biblio comportement mécanique
	- [ ] Thèse Charles Paillet
	- [ ] Décomposition POD / PGD (David Néron/Pierre Ladevèze et Charles Paillet), Alexandre
	- [ ] Modèles d'IA utilisés : TANN, DNN, etc etc
- [x] Apprendre RSA (packing algorithm) et générer des microstructures avec porosités circulaires
- [x] Demander Philip code AMITEX pour FFT

