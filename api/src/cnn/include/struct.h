/**
 * @file
 * @brief Types du module cnn : géométrie d'une convolution ou d'un pooling.
 */
#ifndef CNN_STRUCT_H
    #define CNN_STRUCT_H
    #include "../../layers/include/proto.h"

/**
 * @brief Géométrie d'une convolution 2D ou d'un pooling 2D.
 * @note Proposition de départ, à ajuster. Les tailles de sortie se calculent avec
 * cnn_out_size.
 */
typedef struct cnn_geometry {
    uint64_t kernel_h; /**< Hauteur du noyau. */
    uint64_t kernel_w; /**< Largeur du noyau. */
    uint64_t stride_h; /**< Pas vertical. */
    uint64_t stride_w; /**< Pas horizontal. */
    uint64_t pad_h; /**< Zéros ajoutés en haut et en bas. */
    uint64_t pad_w; /**< Zéros ajoutés à gauche et à droite. */
} cnn_geometry_t;

#endif
