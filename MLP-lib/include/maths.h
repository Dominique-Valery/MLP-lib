#ifndef MATHS_H
#define MATHS_H

#include <stdio.h>

double rando(void);
void remptab(double tableau[], int lignes, int colonnes);
void printt(double tableau[], int lignes, int colonnes);
void sigmoid(double *x, double z);
void prodmatrix(double W[], double X[], double WX[], int lignes_W, int lignes_colonnes_X_W, int colonnes_X);
void addition(double tableau1[], double tableau2[], double *x, int type_x, int lignes_tableau, int colonnes_tableau);
void soustraction(double tableau1[], double tableau2[], double *x, int type_x, int lignes_tableau, int colonnes_tableau);
void multiplication(double tableau1[], double tableau2[], double *x, int type_x, int lignes_tableau, int colonnes_tableau);
double relu(double x);
void leakyrelu(double tableau1[], double tableau2[], int i, int j);
void dleakyrelu(double tableau1[], double tableau2[], int i, int j);
void sigmoidmatrix(double tableau1[], double tableau2[], int i, int j);
void transposee(double tableau[], double tableau_sortie[],  int i, int j);
double logloss(double A, double y);
double loglossmatrix(double A[], double y[], int lignes, int colonnes);
double loglossmatrix2(double A[], double y[], int lignes, int colonnes);
double somme(double tableau[], int lignes, int colonnes);
void dsigmoidmatrix(double A[], double retour[], int lignes, int colonnes);
int load_mnist(double X[], double Y[], int m, FILE *train, FILE *labels);
int load_mnist_2(double X[], double Y[], int m, FILE *train, FILE *labels);
int argmax(double A[], int colonnes, int lignes, int i_colonne);
void softmax(double tab1[], double tab2[], int n_colonnes, int n_lignes, int i_colonnes); 

#endif
