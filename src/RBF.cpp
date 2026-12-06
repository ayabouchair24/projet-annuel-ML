// fichier Aya
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>

#if defined(_WIN32) || defined(__WIN32__)
#define DLLEXPORT __declspec(dllexport)
#else
#define DLLEXPORT
#endif

struct RBFModel {
    int32_t dimensions;
    int32_t n_centers;
    double gamma;
    std::vector<double> centers;
    std::vector<double> weights;
};

static double rbf_response(const double* x_input, const double* center,
                           int32_t dimensions, double gamma) {
    double dist_carr = 0.0;

    for (int32_t j = 0; j < dimensions; ++j) {
        double difference = x_input[j] - center[j];
        dist_carr += difference * difference;
    }

    return std::exp(-gamma * dist_carr);
}

static bool calcul_rbf_weights(std::vector<double> phi_matrix,
                              std::vector<double> target_values_copy,
                              int n_examples,
                              std::vector<double>& solution) {
    for (int row_idx = 0; row_idx < n_examples; ++row_idx) {
        int selected_row = row_idx;

        for (int col_idx = row_idx + 1; col_idx < n_examples; ++col_idx) {
            if (std::abs(phi_matrix[col_idx * n_examples + row_idx]) >
                std::abs(phi_matrix[selected_row * n_examples + row_idx])) {
                selected_row = col_idx;
            }
        }

        if (std::abs(phi_matrix[selected_row * n_examples + row_idx]) < 1e-12)
            return false;

        for (int col_idx = 0; col_idx < n_examples; ++col_idx) {
            std::swap(phi_matrix[row_idx * n_examples + col_idx],
                      phi_matrix[selected_row * n_examples + col_idx]);
        }
        std::swap(target_values_copy[row_idx], target_values_copy[selected_row]);

        for (int col_idx = row_idx + 1; col_idx < n_examples; ++col_idx) {
            double tmp_elimination_multiplier =
                phi_matrix[col_idx * n_examples + row_idx] /
                phi_matrix[row_idx * n_examples + row_idx];

            for (int k = row_idx; k < n_examples; ++k) {
                phi_matrix[col_idx * n_examples + k] -=
                    tmp_elimination_multiplier * phi_matrix[row_idx * n_examples + k];
            }

            target_values_copy[col_idx] -=
                tmp_elimination_multiplier * target_values_copy[row_idx];
        }
    }

    solution.assign(n_examples, 0.0);

    for (int row_idx = n_examples - 1; row_idx >= 0; --row_idx) {
        double tmp_target_value = target_values_copy[row_idx];

        for (int col_idx = row_idx + 1; col_idx < n_examples; ++col_idx) {
            tmp_target_value -= phi_matrix[row_idx * n_examples + col_idx] * solution[col_idx];
        }

        solution[row_idx] = tmp_target_value / phi_matrix[row_idx * n_examples + row_idx];
    }

    return true;
}

extern "C" {

DLLEXPORT RBFModel* create_rbf_model(int32_t dimensions, double gamma) {
    if (dimensions < 1 || !std::isfinite(gamma) || gamma <= 0.0)
        return nullptr;

    return new RBFModel{dimensions, 0, gamma, {}, {}};
}

// Naive RBF
DLLEXPORT int32_t train_naive_rbf(RBFModel* model,
                                 const double* X,
                                 const double* Y,
                                 int32_t n_examples,
                                 int32_t dimensions) {
    if (!model || !X || !Y || n_examples < 1 || dimensions != model->dimensions)
        return -1;

    model->n_centers = n_examples;
    model->centers.assign(X, X + n_examples * dimensions);
    model->weights.clear();

    std::vector<double> phi_matrix(n_examples * n_examples, 0.0);
    std::vector<double> target_values(Y, Y + n_examples);

    for (int row_idx = 0; row_idx < n_examples; ++row_idx) {
        for (int col_idx = 0; col_idx < n_examples; ++col_idx) {
            phi_matrix[row_idx * n_examples + col_idx] = rbf_response(
                X + row_idx * dimensions,
                X + col_idx * dimensions,
                dimensions,
                model->gamma);
        }
    }

    if (!calcul_rbf_weights(phi_matrix, target_values, n_examples, model->weights)) {
        model->weights.clear();
        return -2;
    }

    return 0;
}

// RBF K centres
DLLEXPORT int32_t train_k_centers_rbf(RBFModel* model,
                                     const double* X,
                                     const double* Y,
                                     int32_t n_examples,
                                     int32_t dimensions,
                                     int32_t n_centers) {
    if (!model || !X || !Y || n_examples < 1 || dimensions != model->dimensions ||
        n_centers < 1 || n_centers > n_examples)
        return -1;

    model->n_centers = n_centers;
    model->centers.assign(n_centers * dimensions, 0.0);
    model->weights.clear();

    // Basic initialization: copy the first K examples as starting centers.
    for (int col_idx = 0; col_idx < n_centers; ++col_idx) {
        for (int j = 0; j < dimensions; ++j) {
            model->centers[col_idx * dimensions + j] = X[col_idx * dimensions + j];
        }
    }

    std::vector<int> assignments(n_examples, -1);
    bool changed = true;

    // Lloyd
    while (changed) {
        changed = false;
        std::vector<double> sums(n_centers * dimensions, 0.0);
        std::vector<int> counts(n_centers, 0);

        for (int row_idx = 0; row_idx < n_examples; ++row_idx) {
            int selected_center = 0;
            double best_distance = 0.0;
            bool first_center = true;

            for (int col_idx = 0; col_idx < n_centers; ++col_idx) {
                double dist_carr = 0.0;

                for (int j = 0; j < dimensions; ++j) {
                    double difference = X[row_idx * dimensions + j] -
                        model->centers[col_idx * dimensions + j];
                    dist_carr += difference * difference;
                }

                if (first_center || dist_carr < best_distance) {
                    best_distance = dist_carr;
                    selected_center = col_idx;
                    first_center = false;
                }
            }

            if (assignments[row_idx] != selected_center)
                changed = true;
            assignments[row_idx] = selected_center;
            counts[selected_center]++;

            for (int j = 0; j < dimensions; ++j) {
                sums[selected_center * dimensions + j] += X[row_idx * dimensions + j];
            }
        }

        for (int col_idx = 0; col_idx < n_centers; ++col_idx) {
            if (counts[col_idx] > 0) {
                for (int j = 0; j < dimensions; ++j) {
                    model->centers[col_idx * dimensions + j] =
                        sums[col_idx * dimensions + j] / counts[col_idx];
                }
            }
        }
    }

    // Build Phi (N x K), then calculate Phi^T Phi and Phi^T Y.
    std::vector<double> phi_matrix(n_examples * n_centers, 0.0);
    for (int row_idx = 0; row_idx < n_examples; ++row_idx) {
        for (int col_idx = 0; col_idx < n_centers; ++col_idx) {
            phi_matrix[row_idx * n_centers + col_idx] = rbf_response(
                X + row_idx * dimensions,
                model->centers.data() + col_idx * dimensions,
                dimensions,
                model->gamma);
        }
    }

    std::vector<double> phi_transpose_phi(n_centers * n_centers, 0.0);
    std::vector<double> phi_transpose_targets(n_centers, 0.0);

    for (int col_idx = 0; col_idx < n_centers; ++col_idx) {
        for (int row_idx = 0; row_idx < n_examples; ++row_idx) {
            phi_transpose_targets[col_idx] +=
                phi_matrix[row_idx * n_centers + col_idx] * Y[row_idx];
        }

        for (int other_col = 0; other_col < n_centers; ++other_col) {
            for (int row_idx = 0; row_idx < n_examples; ++row_idx) {
                phi_transpose_phi[col_idx * n_centers + other_col] +=
                    phi_matrix[row_idx * n_centers + col_idx] *
                    phi_matrix[row_idx * n_centers + other_col];
            }
        }
    }

    if (!calcul_rbf_weights(phi_transpose_phi, phi_transpose_targets,
                            n_centers, model->weights)) {
        model->weights.clear();
        return -2;
    }

    return 0;
}

DLLEXPORT double rbf_output(RBFModel* model, const double* x_input) {
    if (!model || !x_input || (int)model->weights.size() != model->n_centers)
        return 0.0;

    double weighted_sum = 0.0;

    for (int col_idx = 0; col_idx < model->n_centers; ++col_idx) {
        weighted_sum += model->weights[col_idx] * rbf_response(
            x_input,
            model->centers.data() + col_idx * model->dimensions,
            model->dimensions,
            model->gamma);
    }

    return weighted_sum;
}

DLLEXPORT double predict_rbf_classification(RBFModel* model, const double* x_input) {
    double weighted_sum = rbf_output(model, x_input);
    return weighted_sum > 0.0 ? 1.0 : (weighted_sum < 0.0 ? -1.0 : 0.0);
}

DLLEXPORT double predict_rbf_regression(RBFModel* model, const double* x_input) {
    return rbf_output(model, x_input);
}

DLLEXPORT int32_t get_num_rbf_centers(RBFModel* model) {
    return model ? model->n_centers : 0;
}

DLLEXPORT void get_rbf_centers(RBFModel* model, double* out) {
    if (!model || !out) return;
    std::copy(model->centers.begin(), model->centers.end(), out);
}

DLLEXPORT void get_rbf_weights(RBFModel* model, double* out) {
    if (!model || !out) return;
    std::copy(model->weights.begin(), model->weights.end(), out);
}

DLLEXPORT void destroy_rbf_model(RBFModel* model) {
    delete model;
}

} // extern "C"
