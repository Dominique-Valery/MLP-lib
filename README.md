# MLP-lib

Bonjour. Si vous etes ici, c'est que vous avez été interessez par ce projet; voici son but, son etat actuel, son avancement, et quelques realisations tests.

## Objectif
MLP-lib est un projet de mon initiative pour permettre aux developpeurs en C, en particulier les debutants comme moi,
de pouvoir realiser des travaux de machine-learning (d'où le nom *__MLP-lib__*) en C, de manière fluide, simple et efficace, peut importe leur système.
Grâce à elle, il sera possible d'obtenir certaines fonctionnalités tres avancés et faciles de Numpy-Python, en C, 
même si la difference technique est colossale. Vous pourrez notamment, remplir des matrices, fqire des operations sur les matrices,
pouvoir effectuer des transposer, des sigmoides, etc…

## Etat actuel
Actuellement, MLP-lib contient des fonctions pour afficher des matrices (**printt**), remplir des matrices (**remptab**),
faire des additions, soustractions, multiplication, sur les matrices (**addition**, **soustraction**, **multiplication**),
calculer des sigmoides, des leaky relu et des logloss (**sigmoid**, **sigmoidmatrix**, **relu**, **leakyrelu**, **logloss**, **loglossmatrix**) 
et des transposees (**transposee**). *Desormais, la bibliothèque peit faire tourner un perceptron, et elle est desormais doté d'une fonction pour pour sommer les elements d'un tableau (**somme**)*.
*Maintenat, la bibliothèque a suffisamment de fonction pour faire tourner un MLP 2 couches, [vous pouvez consulter ici](./tests/test5_reseau_3_neurones.c).*

 
## Avancement
À terme, je projette d'elargir le potentiel de MLP-lib, en lui implementant des fonctions pour la visualition
de dataset, la generation de dataset, simples et tres complexes, et finalement, pouvoir programmer en C comme l'on  programmerai en Python.
Je dois moi même le reconnaitre, il y'a des fonctions que je ne connais pas encore, dont on a probablement besoin, 
mais que je n'ai pas encore implementées parce que, je suis débutant, comme la gestion des erreurs, mais,
progressivement, tout cela va se faire.
La prochaine grande étape majeure est :
- [x] Faire tourner un perceptron.

La conception du perceptron est achevée (vous pouvez consultez [ici](./tests/test3_first_perceptron.c)), la prochaine étape est : 
- [x] Construire un réseau à 3 neurones (c'est fait)
- [x] Construire un MLP deux couches (ça été fait directement dans le meme fichier que le reseau 3 neurones)

La prochaine étape :
- [ ] Construire un MLP profond

## Quelques tests
Ici, je ne vais pas trop m'atarder, mais, vous pouvez consultez les tests que j'ai mené dans le dossier tests du repo
[Voici le lien vers les tests](./tests/)

## Compilation
Pour compiler l'ensemble de la bibliothèque autour d'un projet test :
```bash
gcc -Wall -Iinclude src/maths.c tests/test2.c -o build/test2 -lm
```
par exemple; et pour l'execution :
```bash
./build/test2
```

