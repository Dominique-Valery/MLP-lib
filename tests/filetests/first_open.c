#include <stdio.h>
#include <stdlib.h>

int main(){
     FILE *train = fopen("../mnist/train-images.idx3-ubyte", "rb");
     if (train == NULL){
          printf("Impossible d'ouvrir le fichier d'entrainement\n");
          return 1;
     }
     else {
          printf("fichier d'entrainement ouvert\n");
     }
     FILE *labels = fopen("../mnist/train-labels.idx1-ubyte", "rb");
     if (labels == NULL){
          printf("Impossible d'ouvrir le fichier d'etiquettes\n");
          fclose(train);
          return 1;
     }
     else {
         printf("fichier d'etiquettes ouvert\n");
     }

     fclose(train);
     fclose(labels);

     return 0;
}
