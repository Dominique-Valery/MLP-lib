#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include "../include/maths.h"

double random(){
    double randomi = (double)rand() / RAND_MAX;
    return randomi;
}

void remptab(double tableau[], int lignes, int colonnes){
    int i, j;

    unsigned int seed = (unsigned int)time(NULL) ^ (unsigned int)clock();
    srand(seed);

    for (i = 0; i < lignes; i++){
        for (j = 0; j < colonnes; j++){
            tableau[i * colonnes + j] = random();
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

void relumatrix(double tableau[], int i, int j){
    int n = i * j;
    for (int a = 0; a < n; a++){
        if (tableau[a] < 0){
            tableau[a] *= 0.01;
        }
    }
}
