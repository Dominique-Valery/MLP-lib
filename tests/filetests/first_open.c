#include <stdio.h>
#include <stdlib.h>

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

     unsigned long pixel[784];

     fread(pixel, 1, 784, train);

     for (int i = 0; i < 27; i++){
          for (int j = 0; j < 27; j++){
               if (pixel[i * 27 + j] > 188){
                    printf("#");
               }
               else if (pixel[i * 27 + j] > 78){
                    printf("+");
               }
               else {
                    printf(".");
               }
          }
          printf("\n");
     }



     fclose(train);
     fclose(labels);

     return 0;
}
