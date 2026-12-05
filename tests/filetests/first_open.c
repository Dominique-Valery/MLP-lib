#include <stdio.h>
#include <stdlib.h>

int main(){
     FILE *train = fopen("../../mnist/train-images.idx3-ubyte", "rb");
     if (train == NULL){
          printf("Impossible d'ouvrir le fichier d'entrainement");
          return 1;
     }
     else {
          printf("fichier d'entrainement ouvert");
     }
     FILE *labels = fopen("../../mnist/train-labels.idx1-ubyte", "rb");
     if (labels == NULL){
          printf("Impossible d'ouvrir le fichier d'etiquettes");
          fclose(train);
          return 1;
     }
     else {
         printf("fichier d'etiquettes ouvert");
     }

     fclose(train);
     fclose(labels);

     return 0;
}
