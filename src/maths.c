#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include "../include/maths.h"

double rando(void){
    double randomi = (double)rand() / RAND_MAX;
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

void leakyrelu(double tableau[], int i, int j){
    int n = i * j;
    for (int a = 0; a < n; a++){
        if (tableau[a] < 0){
            tableau[a] *= 0.01;
        }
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
    double tab[n];
    for (int a = 0; a < i; a++){
        for (int b = 0; b < j; b++){
            tab[b * i + a] = tableau[a * j + b];
         }
    }
    for (int c = 0; c < n; c++){
        tableau_sortie[c] = tab[c];
    }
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

double somme(double tableau[], int lignes, int colonnes){
    int m = lignes * colonnes;
    double somme_partielle = 0;
    for (int i = 0; i < m; i++){
        somme_partielle += tableau[i];
    }
    return somme_partielle;
}

void dsigmoidmatrix(double A[], double retour[], int lignes, int colonnes){
    double dA[] = lignes * colonnes;
    multiplication(dA, A, &(double){-1.0}, 0, lignes, colonnes);
    addition(dA, dA, &(double){1.0}, 0, lignes, colonnes);
    mutiplication(retour, A, dA, 2, lignes, colonnes);
}
