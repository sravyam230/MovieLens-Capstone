###############################################################################
# MovieLens Movie Recommendation System
# HarvardX PH125.9x - Data Science: Capstone
# Author: Sravya Mullagiri
#
# This script:
#   1. Builds the edx / final_holdout_test sets (PROVIDED course code).
#   2. Creates a train/test split from edx for model development.
#   3. Builds a sequence of models: mean -> movie effect -> user effect ->
#      regularized movie+user effects -> matrix factorization on the residuals.
#   4. Evaluates ONLY the final chosen model on final_holdout_test and reports RMSE.
#
# NOTE: final_holdout_test is used exclusively for the single final RMSE at the
#       very end. All tuning/model selection is done on splits of edx.
###############################################################################

## ---------------------------------------------------------------------------
## 0. Packages
## ---------------------------------------------------------------------------
if(!require(tidyverse))   install.packages("tidyverse",  repos = "http://cran.us.r-project.org")
if(!require(caret))       install.packages("caret",      repos = "http://cran.us.r-project.org")
if(!require(data.table))  install.packages("data.table", repos = "http://cran.us.r-project.org")
if(!require(recosystem))  install.packages("recosystem", repos = "http://cran.us.r-project.org")

library(tidyverse)
library(caret)
library(data.table)   # fast grouped aggregation on the ~9M-row dataset
library(recosystem)   # parallel matrix factorization (LIBMF)

###############################################################################
## 1. Create edx and final_holdout_test sets   ---  PROVIDED COURSE CODE
##    (unchanged from the project instructions; everything after this is ours)
###############################################################################

options(timeout = 120)

# Locate the MovieLens 10M zip. A local copy is used if one can be found (next
# to this script or in Downloads, under either name); GroupLens is only a fallback.
home <- Sys.getenv("USERPROFILE"); if (home == "") home <- path.expand("~")
candidates <- c("ml-10M100K.zip", "ml-10m.zip",
                file.path(home, "Downloads", "ml-10M100K.zip"),
                file.path(home, "Downloads", "ml-10m.zip"))
dl <- candidates[file.exists(candidates)][1]           # first copy found, else NA
if (is.na(dl)) {                                       # none found: download it
  dl <- "ml-10M100K.zip"
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)
}

ratings_file <- "ml-10M100K/ratings.dat"
if(!file.exists(ratings_file))
  unzip(dl, ratings_file)

movies_file <- "ml-10M100K/movies.dat"
if(!file.exists(movies_file))
  unzip(dl, movies_file)

# Clear message if the data still isn't available, rather than a cryptic failure.
if (!file.exists(ratings_file) || !file.exists(movies_file))
  stop("MovieLens 10M data not found. Put ml-10M100K.zip next to this script ",
       "or in your Downloads folder, then run again.")

ratings <- as.data.frame(str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
                         stringsAsFactors = FALSE)
colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")
ratings <- ratings %>%
  mutate(userId = as.integer(userId),
         movieId = as.integer(movieId),
         rating = as.numeric(rating),
         timestamp = as.integer(timestamp))

movies <- as.data.frame(str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
                        stringsAsFactors = FALSE)
colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>% mutate(movieId = as.integer(movieId))

movielens <- left_join(ratings, movies, by = "movieId")

# Final hold-out test set will be 10% of MovieLens data
set.seed(1, sample.kind = "Rounding") # if using R 3.6 or later
test_index <- createDataPartition(y = movielens$rating, times = 1, p = 0.1, list = FALSE)
edx <- movielens[-test_index,]
temp <- movielens[test_index,]

# Make sure userId and movieId in final hold-out test set are also in edx set
final_holdout_test <- temp %>%
  semi_join(edx, by = "movieId") %>%
  semi_join(edx, by = "userId")

# Add rows removed from final hold-out test set back into edx set
removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)

rm(dl, ratings, movies, test_index, temp, movielens, removed)

###############################################################################
## 2. Loss function
###############################################################################
# Root Mean Squared Error: the metric the project is graded on.
RMSE <- function(true_ratings, predicted_ratings){
  sqrt(mean((true_ratings - predicted_ratings)^2))
}

###############################################################################
## 2b. Feature engineering: extract movie release year from the title
###############################################################################
# Every title ends with its release year in parentheses, e.g. "Toy Story (1995)".
# We pull it out as an integer feature; it drives a strong, interpretable signal
# (older films are rated higher -- most likely survivorship bias).
edx <- edx %>%
  mutate(year = as.integer(str_match(title, "\\((\\d{4})\\)\\s*$")[, 2]))
final_holdout_test <- final_holdout_test %>%
  mutate(year = as.integer(str_match(title, "\\((\\d{4})\\)\\s*$")[, 2]))

###############################################################################
## 3. Train / test split FROM edx (final_holdout_test stays sealed)
###############################################################################
# We hold out 20% of edx as an internal test set to tune and compare models.
set.seed(1, sample.kind = "Rounding")
idx       <- createDataPartition(y = edx$rating, times = 1, p = 0.2, list = FALSE)
train_set <- edx[-idx, ]
temp_test <- edx[idx, ]

# Keep only test rows whose movie & user also appear in train (avoids NA predictions),
# and return the dropped rows to the training set.
test_set  <- temp_test %>% semi_join(train_set, by = "movieId") %>%
                           semi_join(train_set, by = "userId")
removed   <- anti_join(temp_test, test_set)
train_set <- rbind(train_set, removed)
rm(temp_test, removed, idx)

# data.table copies for fast aggregation
train_dt <- as.data.table(train_set)
test_dt  <- as.data.table(test_set)

###############################################################################
## 4. Model building (all evaluated on the internal test_set)
###############################################################################
mu <- mean(train_dt$rating)

## 4.1 Baseline: predict the overall mean for every rating ------------------
rmse_naive <- RMSE(test_dt$rating, mu)

## 4.2 Movie effect b_i ------------------------------------------------------
# Some movies are rated higher than others; b_i is the average deviation
# of a movie's ratings from the overall mean.
b_i <- train_dt[, .(b_i = mean(rating - mu)), by = movieId]
pr  <- copy(test_dt); pr[b_i, on = "movieId", b_i := i.b_i]; pr[is.na(b_i), b_i := 0]
rmse_movie <- RMSE(pr$rating, mu + pr$b_i)

## 4.3 Movie + User effect b_u ----------------------------------------------
# Some users rate systematically higher/lower; b_u is the user's average
# deviation after removing mu and the movie effect.
tr  <- copy(train_dt); tr[b_i, on = "movieId", b_i := i.b_i]
b_u <- tr[, .(b_u = mean(rating - mu - b_i)), by = userId]
pr  <- copy(test_dt)
pr[b_i, on = "movieId", b_i := i.b_i]; pr[is.na(b_i), b_i := 0]
pr[b_u, on = "userId",  b_u := i.b_u]; pr[is.na(b_u), b_u := 0]
rmse_user <- RMSE(pr$rating, mu + pr$b_i + pr$b_u)

## 4.4 Regularized movie + user effects -------------------------------------
# Movies/users with very few ratings give noisy effect estimates. Regularization
# shrinks those estimates toward 0 by penalising with lambda. We tune lambda on
# the internal test set.
lambdas <- seq(0, 10, 0.25)
rmses <- sapply(lambdas, function(l){
  b_i <- train_dt[, .(b_i = sum(rating - mu) / (.N + l)), by = movieId]
  trl <- copy(train_dt); trl[b_i, on = "movieId", b_i := i.b_i]
  b_u <- trl[, .(b_u = sum(rating - mu - b_i) / (.N + l)), by = userId]
  p   <- copy(test_dt)
  p[b_i, on = "movieId", b_i := i.b_i]; p[is.na(b_i), b_i := 0]
  p[b_u, on = "userId",  b_u := i.b_u]; p[is.na(b_u), b_u := 0]
  RMSE(p$rating, mu + p$b_i + p$b_u)
})
lambda     <- lambdas[which.min(rmses)]   # best penalty
rmse_reg   <- min(rmses)

## 4.4b Release-year effect b_y (regularized) -------------------------------
# Extend the regularized bias model with the release-year effect: estimate b_y
# on the residual left after the movie and user terms.
b_i <- train_dt[, .(b_i = sum(rating - mu) / (.N + lambda)), by = movieId]
trl <- copy(train_dt); trl[b_i, on = "movieId", b_i := i.b_i]
b_u <- trl[, .(b_u = sum(rating - mu - b_i) / (.N + lambda)), by = userId]
trl[b_u, on = "userId", b_u := i.b_u]
b_y <- trl[, .(b_y = sum(rating - mu - b_i - b_u) / (.N + lambda)), by = year]
py <- copy(test_dt)
py[b_i, on = "movieId", b_i := i.b_i]; py[is.na(b_i), b_i := 0]
py[b_u, on = "userId",  b_u := i.b_u]; py[is.na(b_u), b_u := 0]
py[b_y, on = "year",    b_y := i.b_y]; py[is.na(b_y), b_y := 0]
rmse_year <- RMSE(py$rating, mu + py$b_i + py$b_u + py$b_y)

## 4.5 Matrix factorization on the residuals (recosystem / LIBMF) -----------
# The bias model captures "this movie/user/era is generally high/low" but not
# interactions like "users who like sci-fi". We model the leftover residual
# r - (mu + b_i + b_u + b_y) with matrix factorization, then add it back.
trl[b_y, on = "year", b_y := i.b_y]
trl[, resid := rating - mu - b_i - b_u - b_y]
pr <- copy(py)

set.seed(1)
train_mf <- data_memory(trl$userId, trl$movieId, rating = trl$resid, index1 = TRUE)
test_mf  <- data_memory(pr$userId,  pr$movieId,                      index1 = TRUE)
reco <- Reco()
reco$train(train_mf, opts = list(dim = 30, lrate = 0.1,
                                 costp_l2 = 0.05, costq_l2 = 0.05,
                                 niter = 25, nthread = 4, verbose = FALSE))
resid_hat <- reco$predict(test_mf, out_memory())
pred_mf   <- mu + pr$b_i + pr$b_u + pr$b_y + resid_hat
pred_mf   <- pmin(pmax(pred_mf, 0.5), 5)   # clamp to the valid 0.5-5 range
rmse_mf   <- RMSE(pr$rating, pred_mf)

# Comparison of all models on the internal test set
results <- tibble(
  Method = c("Just the average",
             "Movie effect",
             "Movie + User effects",
             sprintf("Regularized Movie + User (lambda = %.2f)", lambda),
             "+ Release-year effect",
             "+ Matrix Factorization (final model)"),
  RMSE   = c(rmse_naive, rmse_movie, rmse_user, rmse_reg, rmse_year, rmse_mf)
)
print(results)

###############################################################################
## 5. FINAL MODEL on final_holdout_test  (used exactly once, here)
###############################################################################
# Refit the chosen model on ALL of edx, then predict final_holdout_test.
edx_dt <- as.data.table(edx)
fh_dt  <- as.data.table(final_holdout_test)
mu_f   <- mean(edx_dt$rating)

b_i_f <- edx_dt[, .(b_i = sum(rating - mu_f) / (.N + lambda)), by = movieId]
ef    <- copy(edx_dt); ef[b_i_f, on = "movieId", b_i := i.b_i]
b_u_f <- ef[, .(b_u = sum(rating - mu_f - b_i) / (.N + lambda)), by = userId]
ef[b_u_f, on = "userId", b_u := i.b_u]
b_y_f <- ef[, .(b_y = sum(rating - mu_f - b_i - b_u) / (.N + lambda)), by = year]
ef[b_y_f, on = "year", b_y := i.b_y]
ef[, resid := rating - mu_f - b_i - b_u - b_y]

ph <- copy(fh_dt)
ph[b_i_f, on = "movieId", b_i := i.b_i]; ph[is.na(b_i), b_i := 0]
ph[b_u_f, on = "userId",  b_u := i.b_u]; ph[is.na(b_u), b_u := 0]
ph[b_y_f, on = "year",    b_y := i.b_y]; ph[is.na(b_y), b_y := 0]

set.seed(1)
train_mf_f <- data_memory(ef$userId, ef$movieId, rating = ef$resid, index1 = TRUE)
test_mf_f  <- data_memory(ph$userId, ph$movieId,                    index1 = TRUE)
reco_f <- Reco()
reco_f$train(train_mf_f, opts = list(dim = 30, lrate = 0.1,
                                     costp_l2 = 0.05, costq_l2 = 0.05,
                                     niter = 25, nthread = 4, verbose = FALSE))
resid_hat_f <- reco_f$predict(test_mf_f, out_memory())
final_pred  <- mu_f + ph$b_i + ph$b_u + ph$b_y + resid_hat_f
final_pred  <- pmin(pmax(final_pred, 0.5), 5)

final_rmse <- RMSE(final_holdout_test$rating, final_pred)
cat("\n=====================================================\n")
cat(sprintf("FINAL RMSE on final_holdout_test: %.5f\n", final_rmse))
cat("=====================================================\n")
