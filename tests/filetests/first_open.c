#include <stdio.h>
#include <stdlib.h>

int load_mnist(double X[], double Y[], int m, FILE *train, FILE *labels){
     fread(train, 16, SEEK_SET);
     fread(labels, 8, SEEK_SET);

     size_t test1, test2;
     unsigned char pixels[784], labs;
     int n = 0;
     while (n < m){
          test1 = fread(pixels, 1, 784, train);
          if (test1 != 784){
               printf("Erreur, impossibilité de lire correctement l'image\n");
               return 1;
          }
          else {
               test2 = fread(&labs, 1, 1, labels);
               if (test2 != 1){
                    printf("Problème lors de la lecture de l'etiquette\n");
               }
               else {
                    if (labs == 0 || labs == 1){
                         for (int i = 0; i < 783; i++){
                              X[i * m + n] = pixel[i] / 255.0;
                         }
                         n++;
                    }
               }
          }
     }
     return n;
}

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

     unsigned char pixel[784], labs;

     fread(pixel, 1, 784, train);
     fread(&labs, 1, 1, labels);

     printf("\n %d \n", labs);
     for (int i = 0; i < 28; i++){
          for (int j = 0; j < 28; j++){
               if (pixel[i * 28 + j] > 100){
                    printf("#");
               }
               else if (pixel[i * 28 + j] > 80){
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
