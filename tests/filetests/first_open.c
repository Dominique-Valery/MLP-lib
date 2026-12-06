#include <stdio.h>
#include <stdlib.h>
#include "../../include/maths.h"

int main(){
     FILE *train = fopen("mnist/train-images.idx3-ubyte", "rb");
     if (train == NULL){
          printf("Impossible d'ouvrir le fichier d'entrainement\n");
          return 1;
     }
     else {
          printf("fichier d'entrainement ouvert\n");
     }
     FILE *labels = fopen("mnist/train-labels.idx1-ubyte", "rb");
     if (labels == NULL){
          printf("Impossible d'ouvrir le fichier d'etiquettes\n");
          fclose(train);
          return 1;
     }
     else {
         printf("fichier d'etiquettes ouvert\n");
     }

     unsigned char trainentete[16], labelsentete[8];
     size_t n_t, n_y;

     n_t = fread(trainentete, 1, 16, train);
     n_y = fread(labelsentete, 1, 8, labels);
     if (n_t != 16){
          printf("Lecture de l'entete de train incomplete\n");
     }
     else if (n_y != 8){
          printf("Lecture de l'entete de labels incomplete\n");
     }
     else {
          printf("Lecture des entete reussi\n");
     }

     int m = 2000;

     double *X = malloc((784 * m) * sizeof(double));
     double *Y = malloc(m * sizeof(double));

     int n = load_mnist(X, Y, m, train, labels);

     printf("Nombre d'images chargées : %d\n", n);





     fclose(train);
     fclose(labels);
     free(X);
     free(Y);

     return 0;
}
