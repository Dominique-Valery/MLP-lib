#include <stdlib.h>
#include <stdio.h>
#include "../include/maths.h"
#include <math.h>

typedef struct {
     double *W;
     double *b;
     double *Z;
     double *A;
     double *dZ;
     double *dW;
     double *db;
     int n_entrees;
     int n_neurones;
} Couche;

Couche create_couche(int n_entrees, int n_neurones, int m){
     Couche couche;
     couche.n_entrees = n_entrees;
     couche.n_neurones = n_neurones;
     couche.W = malloc((n_neurones * n_entrees) * sizeof(double));
     couche.b = calloc(n_neurones, sizeof(double));
     couche.dW = malloc((n_neurones * n_entrees) * sizeof(double));
     couche.db = malloc(n_neurones * sizeof(double));
     couche.Z = malloc((n_neurones * m) * sizeof(double));
     couche.A = malloc((n_neurones * m) * sizeof(double));
     couche.dZ = malloc((n_neurones * m) * sizeof(double));

     remptab(couche.W, n_neurones, n_entrees);
     for (int i = 0; i < (n_neurones * n_entrees); i++){
          couche.W[i] = couche.W[i] * (sqrt(2.0 / n_entrees) / 0.2887);
     }

     return couche;
}

void liberer_couche(Couche couche){
     free(couche.W);
     free(couche.A);
     free(couche.Z);
     free(couche.b);
     free(couche.dW);
     free(couche.db);
     free(couche.dZ);
}

void rempcouche(Couche network[], int n_couches, int reference[], int m){

     for (int i = 0; i < n_couches; i++){
          network[i] = create_couche(reference[i], reference[i + 1], m);
     }
}

void liberer_couche_matrix(Couche couche[], int taille){
     for (int i = 0; i < taille; i++){
          liberer_couche(couche[i]);
     }
}

void forward_propagation(Couche network[], int n_couches, double X[], int m){
     double *pointeur;
     for (int i = 0; i < n_couches; i++){
          if (i == 0){
               pointeur = X;
          }
          else {
               pointeur = network[i - 1].A;
          }
          if (i != n_couches - 1){
               prodmatrix(network[i].W, pointeur, network[i].Z, network[i].n_neurones, network[i].n_entrees, m);
               addition(network[i].Z, network[i].Z, network[i].b, 1, network[i].n_neurones, m);
               leakyrelu(network[i].Z, network[i].A, network[i].n_neurones, m);
          }
          else {
               prodmatrix(network[i].W, pointeur, network[i].Z, network[i].n_neurones, network[i].n_entrees, m);
               addition(network[i].Z, network[i].Z, network[i].b, 1, network[i].n_neurones, m);
               for (int k = 0; k < m; k++){
                    softmax(network[i].Z, network[i].A, m, network[i].n_neurones, k);
               }
          }


     }
}

void back_propagation(Couche network[], double X[], double Y[], int n_couches, int m){

     double *pointeur, *transpo;
     for (int i = n_couches - 1; i >= 0; i--){
          transpo = malloc((network[i].n_entrees * m) * sizeof(double));
          if (i == 0){
               pointeur = X;
               transposee(pointeur, transpo, network[i].n_entrees, m);
          }
          else {
               pointeur = network[i - 1].A;
               transposee(pointeur, transpo, network[i].n_entrees, m);
          }
          if (i == n_couches - 1){
               soustraction(network[i].dZ, network[i].A, Y, 2, network[i].n_neurones, m);
          }
          else {
               double *W_T = malloc((network[i + 1].n_entrees * network[i + 1].n_neurones) * sizeof(double));
               transposee(network[i + 1].W, W_T, network[i + 1].n_neurones, network[i + 1].n_entrees);
               double *receiver = malloc((network[i + 1].n_entrees * m) * sizeof(double));
               dleakyrelu(network[i].A, network[i].dZ, network[i].n_neurones, m);
               prodmatrix(W_T, network[i + 1].dZ, receiver, network[i + 1].n_entrees, network[i + 1].n_neurones, m);
               multiplication(network[i].dZ, receiver, network[i].dZ, 2, network[i].n_neurones, m);

               free(W_T);
               free(receiver);


          }

          prodmatrix(network[i].dZ, transpo, network[i].dW, network[i].n_neurones, m, network[i].n_entrees);
          multiplication(network[i].dW, network[i].dW, &(double){1.00/m}, 0, network[i].n_neurones, network[i].n_entrees);

          for (int j = 0; j < network[i].n_neurones; j++){

               network[i].db[j] = somme(&network[i].dZ[j * m], 1, m);
               network[i].db[j] /= m;
          }

          free(transpo);


     }

}

void update(double W[], double b[], double dW[], double db[], int n_entrees, int n_neurones, double learning_rate){
     multiplication(dW, dW, &learning_rate, 0, n_neurones, n_entrees);
     soustraction(W, W, dW, 2, n_neurones, n_entrees);

     multiplication(db, db, &learning_rate, 0, n_neurones, 1);
     soustraction(b, b, db, 2, n_neurones, 1);
}
int loading(double X[], double Y[], int m, FILE *train, FILE *labels, int x){

     if (x == 0){
          fseek(train, 16, SEEK_SET);
          fseek(labels, 8, SEEK_SET);
     }

     size_t test1, test2;
     unsigned char pixels[784], labs;
     int n = 0;
     while (n < m){
          test1 = fread(pixels, 1, 784, train);
          if (test1 != 784){
               printf("Erreur, impossibilité de lire correctement l'image\n");
               return n;
          }
          else {
               test2 = fread(&labs, 1, 1, labels);
               if (test2 != 1){
                    printf("Problème lors de la lecture de l'etiquette\n");
                    return n;
               }
               else {

                    for (int i = 0; i < 784; i++){
                         X[i * m + n] = pixels[i] / 255.0;
                    }
                    Y[labs * m + n] = 1;
                    n++;
               }
          }
     }
     return n;
}

void training(Couche network[], int n_couches, int m, double learning_rate, FILE *train, FILE *labels){

     double *X = malloc((784 * m) * sizeof(double));
     double *Y = calloc((10 * m), sizeof(double));
     int n_iter;
     if ((60000 % m) != 0 || (10000 % m) != 0){
          printf("Veuillez entrer une taille de paquet qui puisse diviser 60000 en entier");
          exit(1);
     }
     else {
          n_iter = 60000 / m;
     }
     int b = 0, n = 0, z = 0;
     for (int x = 0; x < n_iter; x++){
          for (int w = 0; w < (10 * m); w++){
               Y[w] = 0;
          }
          z = loading(X, Y, m, train, labels, x);

          for (int y = 0; y < 4; y++){

               forward_propagation(network, n_couches, X, m);
               back_propagation(network, X, Y, n_couches, m);

               for (int a = 0; a < n_couches; a++){
                    update(network[a].W, network[a].b, network[a].dW, network[a].db, network[a].n_entrees, network[a].n_neurones, learning_rate);
               }

          }
          b++;
          if (b == 100){
               printf("Iteration %d, Coût N° %d = %f \n", x + 1, n + 1, loglossmatrix2(network[n_couches - 1].A, Y, network[n_couches - 1].n_neurones, m));
               b = 0;
               n++;
          }
     }

     free(X);

     printf("Nombre d'images chargées :%d\n", (60000 / z));

     printf("Après %d itération, le coût final est %f\n", n_iter, loglossmatrix2(network[n_couches - 1].A, Y, network[n_couches - 1].n_neurones, m));
     free(Y);

}

void accuracy(Couche network[], int m, int n_couches, FILE *test, FILE *ltest){
     int b = 0;
     double *X = malloc((m * 784) * sizeof(double));
     double *Y = calloc((m * 10), sizeof(double))
     for (int y = 0; y < (10000 / m); y++){
          for (int w = 0; w < (m * 10); m++){
               Y[w] = 0;
          }
          forward_propagation(network, n_couches, X, m);

          int a, c;
          for (int i = 0; i < m; i++){
               a = argmax(network[n_couches - 1].A, m, network[n_couches - 1].n_neurones, i);
               c = argmax(Y, m, network[n_couches - 1].n_neurones, i);

               if (a == c){
                    b++;
               }
          }
     }
     printf("La précision du reseau sur ce dataset est de %.5f%% \n", ((double)b / m) * 100);
     free(X);
     free(Y);
}

int main(void){



     FILE *train = fopen("mnist/train-images.idx3-ubyte", "rb");
     if (train == NULL){
          printf("Impossible d'ouvrir le fichier d'entrainement\n");
          return 1;
     }
     FILE *labels = fopen("mnist/train-labels.idx1-ubyte", "rb");
     if (labels == NULL){
          printf("Impssible de charger les etiquettes\n");
          fclose(train);
          return 1;
     }
     FILE *test = fopen("mnist/t10k-images.idx3-ubyte", "rb");
     if (test == NULL){
          printf("Ouverture du fichier test impossible\n");
          return 1;
     }
     FILE *ltest = fopen("mnist/t10k-labels.idx1-ubyte", "rb");
     if (ltest == NULL){
          printf("Ouverture des labels de test impossible\n");
          fclose(test);
          return 1;
     }


     int m = 32;
     double *X_test = malloc((784 * x) * sizeof(double));
     double *Y_test = calloc((10 * x), sizeof(double));

     int architecture[] = {784, 32, 10};
     int n_couches = (sizeof(architecture) / sizeof(int) - 1);
     Couche mlp[n_couches];
     rempcouche(mlp, n_couches, architecture, m);

     training(mlp, n_couches, m, 0.5, train, labels);



     int o = load_mnist_2(X_test, Y_test, m, test, ltest);
     printf("retour du nombre d'images chargées pour le test : %d\n", o);
     accuracy(mlp, X_test, Y_test, x, n_couches);


     liberer_couche_matrix(mlp, n_couches);
     fclose(train);
     fclose(labels);
     free(X_test);
     free(Y_test);
     fclose(test);
     fclose(ltest);

     
     return 0;
}


