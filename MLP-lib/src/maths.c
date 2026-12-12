#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include "../include/maths.h"

double rando(void){
    double randomi = (double)rand() / RAND_MAX - 0.5;
    return randomi;
}

void remptab(double tableau[], int lignes, int colonnes){
    int i, j;

    unsigned int seed = (unsigned int)time(NULL) ^ (unsigned int)clock();
    srand(seed);

    for (i = 0; i < lignes; i++){
        for (j = 0; j < colonnes; j++){
            tableau[i * colonnes + j] = rando();
        }
    }
}

void printt(double tableau[], int lignes, int colonnes){
    int i, j;

    for (i = 0; i < lignes; i++){
        for (j = 0; j < colonnes; j++){
            printf("%f     ",tableau[i * colonnes + j]);
        }
        printf("\n");
    }
}

void sigmoid(double *x, double z){
    *x = 1.0 / (1.0 + exp(-z));
}

void prodmatrix(double W[], double X[], double WX[], int lignes_W, int lignes_colonnes_X_W, int colonnes_X){
    
    for (int i = 0; i < lignes_W; i++){
        
        for (int j = 0; j < colonnes_X; j++){
            
            WX[i * colonnes_X + j] = 0;

            for (int k = 0; k < lignes_colonnes_X_W; k++){
                WX[i * colonnes_X + j] += W[i * lignes_colonnes_X_W + k]*X[k * colonnes_X + j];
            }
        }
    }
}

void addition(double tableau1[], double tableau2[], double *x, int type_x, int lignes_tableau, int colonnes_tableau){
    if (type_x == 0){

        int a = lignes_tableau * colonnes_tableau;

        for (int i = 0; i < a; i++){
            tableau1[i] = tableau2[i] + *x;
        }
    }
    else if (type_x == 1)  {
        for (int i = 0; i < lignes_tableau; i++){
            for (int j = 0; j < colonnes_tableau; j++){
                tableau1[i * colonnes_tableau + j] = tableau2[i * colonnes_tableau + j] + x[i];
            }
        }
    }
     else {
        for (int i = 0; i < lignes_tableau; i++){
            for (int j = 0; j < colonnes_tableau; j++){
                tableau1[i * colonnes_tableau + j] = tableau2[i * colonnes_tableau + j] + x[i * colonnes_tableau + j];
            }
        }
    }
}

void soustraction(double tableau1[], double tableau2[], double *x, int type_x, int lignes_tableau, int colonnes_tableau){
    if (type_x == 0){

        int a = lignes_tableau * colonnes_tableau;

        for (int i = 0; i < a; i++){
            tableau1[i] = tableau2[i] - *x;
        }
    }
    else if (type_x == 1) {
        for (int i = 0; i < lignes_tableau; i++){
            for (int j = 0; j < colonnes_tableau; j++){
                tableau1[i * colonnes_tableau + j] = tableau2[i * colonnes_tableau + j] - x[i];
            }
        }
    }
     else {
        for (int i = 0; i < lignes_tableau; i++){
            for (int j = 0; j < colonnes_tableau; j++){
                tableau1[i * colonnes_tableau + j] = tableau2[i * colonnes_tableau + j] - x[i * colonnes_tableau + j];
            }
        }
    }
}

void multiplication(double tableau1[], double tableau2[], double *x, int type_x, int lignes_tableau, int colonnes_tableau){
    if (type_x == 0){

        int a = lignes_tableau * colonnes_tableau;

        for (int i = 0; i < a; i++){
            tableau1[i] = tableau2[i] * *x;
        }
    }
    else if (type_x == 1) {
        for (int i = 0; i < lignes_tableau; i++){
            for (int j = 0; j < colonnes_tableau; j++){
                tableau1[i * colonnes_tableau + j] = tableau2[i * colonnes_tableau + j] * x[i];
            }
        }
    }
    else {
        for (int i = 0; i < lignes_tableau; i++){
            for (int j = 0; j < colonnes_tableau; j++){
                tableau1[i * colonnes_tableau + j] = tableau2[i * colonnes_tableau + j] * x[i * colonnes_tableau + j];
            }
        }
    }
}

double relu(double x){
    return x > 0 ? x : 0;
}

void leakyrelu(double tableau1[], double tableau2[], int i, int j){
    int n = i * j;
    for (int a = 0; a < n; a++){
        if (tableau1[a] < 0){
            tableau2[a] = tableau1[a] * 0.01;
        }
        else {
            tableau2[a] = tableau1[a];
        }
    }
}

void dleakyrelu(double tableau1[], double tableau2[], int i, int j){
     int n = i * j;
     for (int a = 0; a < n; a++){
         if (tableau1[a] < 0){tableau2[a] = 0.01;}
         else {tableau2[a] = 1;}
     }
}

void sigmoidmatrix(double tableau1[], double tableau2[], int i, int j){
    int n = i * j;
    for (int a = 0; a < n; a++){
        tableau2[a] = 1.0/(1.0 + exp(-(tableau1[a])));
    }
}

void transposee(double tableau[], double tableau_sortie[],  int i, int j){
    int n = i * j;
    double *tab = malloc(n * sizeof(double));
    for (int a = 0; a < i; a++){
        for (int b = 0; b < j; b++){
            tab[b * i + a] = tableau[a * j + b];
         }
    }
    for (int c = 0; c < n; c++){
        tableau_sortie[c] = tab[c];
    }

    free(tab);
}

double logloss(double A, double y){
    if (A < 1e-14){
        A = 1e-14;
        printf("A n'est pas dans l'intervalle, par consequent, nous travaillerons avec A = 1e-14\n");
    }
    else if (A > 1 - 1e-14){
        A = 1 - 1e-14;
        printf("A n'est pas dans l'intervalle, par consequent, nous utiliserons A = 1 - 1e-14\n");
    }

    return -((y * log(A)) + ((1 - y) * log(1 - A)));
}

double loglossmatrix(double A[], double y[], int lignes, int colonnes){
    int m = lignes * colonnes;
    double Log_partiel = 0.00000000;
    double A_i;
    for (int i = 0; i < m; i++){
        if (A[i] < 1e-14){
            A_i = 1e-14;
        }
        else if (A[i] > 1 - 1e-14){
            A_i = 1 - 1e-14;
        }
        else {
            A_i = A[i];
        }

        Log_partiel += -((y[i] * log(A_i)) + ((1 - y[i]) * log(1 - A_i)));
    }
    return Log_partiel/m;
}

double loglossmatrix2(double A[], double y[], int lignes, int colonnes){
    double Log_partiel1 = 0.00000000, Log_partiel2 = 0.00000000;
    double A_i;
    for (int j = 0; j < colonnes; j++){
        for (int i = 0; i < lignes; i++){
             
            if (A[i * colonnes + j] < 1e-14){
                 A_i = 1e-14;
            }
            else if (A[i * colonnes + j] > 1 - 1e-14){
                 A_i = 1 - 1e-14;
            }
            else {
                 A_i = A[i * colonnes + j];
            }

            Log_partiel1 += -(y[i * colonnes + j] * log(A_i));
        }

        Log_partiel2 += Log_partiel1;
        Log_partiel1 = 0.000000;
        
    }
    return Log_partiel2/colonnes;
}

double somme(double tableau[], int lignes, int colonnes){
    int m = lignes * colonnes;
    double somme_partielle = 0;
    for (int i = 0; i < m; i++){
        somme_partielle += tableau[i];
    }
    return somme_partielle;
}

void dsigmoidmatrix(double A[], double retour[], int lignes, int colonnes){
    double *dA = malloc((lignes * colonnes) * sizeof(double));
    multiplication(dA, A, &(double){-1.0}, 0, lignes, colonnes);
    addition(dA, dA, &(double){1.0}, 0, lignes, colonnes);
    multiplication(retour, A, dA, 2, lignes, colonnes);
    free(dA);
}

/*Optionnel, mais c'est juste pour charger vos donnees directement dans votre entrainement si vous utilisez MNIST*/

int load_mnist(double X[], double Y[], int m, FILE *train, FILE *labels){
     fseek(train, 16, SEEK_SET);
     fseek(labels, 8, SEEK_SET);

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
                    if (labs == 0 || labs == 1){
                         for (int i = 0; i < 784; i++){
                              X[i * m + n] = pixels[i] / 255.0;
                         }
                         Y[n] = labs;
                         n++;
                    }
               }
          }
     }
     return n;
}

int load_mnist_2(double X[], double Y[], int m, FILE *train, FILE *labels){
     fseek(train, 16, SEEK_SET);
     fseek(labels, 8, SEEK_SET);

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


int argmax(double *A, int n, int i, int i_colonne){
     int max_index = i_colonne;
     double max = A[max_index];
     
     for(int a = 0; a < i; a++){
          if(A[a * n + i_colonne] > max){
               max_index = a * n + i_colonne;
               max = A[a * n + i_colonne];
          }
     }
     return max_index;
}

void softmax(double tab1[], double tab2[], int n_colonnes, int n_neurones, int i_colonne){
     double n = 0;
     int pos = argmax(tab1, n_colonnes, n_neurones, i_colonne);
     for (int i = 0; i < n_neurones; i++){
          n += exp((tab1[i * n_colonnes + i_colonne]) - (tab1[pos]));
     }
     for (int i = 0; i < n_neurones; i++){
          tab2[i * n_colonnes + i_colonne] = (exp((tab1[i * n_colonnes + i_colonne]) - (tab1[pos])) / n);
     }
}
