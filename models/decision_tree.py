"""Binary decision tree classifier using the minimum classification error heuristic."""

import numpy as np
import statistics

class DT:
    """
    This class defines the decision tree implementation.  It comes
    with a partial implementation for the tree data structure that
    will enable us to print the tree in a canonical form.
    """

    def __init__(self, opts):
        """
        Initialize our internal state.
        """

        self.opts = opts

        # initialize the tree data structure.  all tree nodes have a
        # "is_leaf" field that is true for leaves and false otherwise.
        # leaves have an assigned class (+1 or -1).  internal nodes
        # have a feature to split on, a left child (for when the
        # feature value is < 0.5) and a right child (for when the
        # feature value is >= 0.5)
        
        self.is_leaf = True
        self.label = 1

    def online(self):
        """
        Our decision trees are batch
        """
        return False

    def __repr__(self):
        """
        Return a string representation of the tree
        """
        return self.display_tree(0)

    def display_tree(self, depth):
        # recursively display a tree
        if self.is_leaf:
            return (" " * (depth*2)) + "Leaf " + repr(int(self.label)) + "\n"
        else:
            return (" " * (depth*2)) + "Branch " + repr(self.feature) + "\n" + \
                      self.left.display_tree(depth+1) + \
                      self.right.display_tree(depth+1)

    def predict(self, X):
        """
        Traverse the tree for each row of X. Features are thresholded at 0.5:
        below goes left, otherwise right. 
        """
        N = X.shape[0]
        preds = np.empty(N, dtype=float)

        for n in range(N):
            node = self

            while not node.is_leaf:
                if X[n, node.feature] < 0.5:
                    node = node.left
                else:
                    node = node.right

            preds[n] = node.label

        return preds

    def train_dt(self, X, y, remaining_depth, used_features):
        """
        recursively build the decision tree
        """

        # Get the size of the data set (samples x features)
        N, d = X.shape

        # Check to see if we're either out of depth or no longer
        # have any decisions to make
        if remaining_depth <= 0 or len(np.unique(y)) <= 1:
            # We'd better end at this point. Need to figure
            # out the label to return
            self.is_leaf = True
            self.label = statistics.mode(y)

        else:
            # Examine error on all features (linear search)
            # Find best feature
            # Split on that into left and right subtrees

            best_feature = None
            best_error = float("inf")

            for feature in range(d):
                if feature in used_features:
                    continue

                left_id = X[:, feature] < 0.5
                right_id = X[:, feature] >= 0.5

                if np.sum(left_id) == 0 or np.sum(right_id) == 0:
                    continue

                left_y = y[left_id]
                right_y = y[right_id]

                left_g = statistics.mode(left_y)
                right_g = statistics.mode(right_y)

                left_error = np.sum(left_y != left_g)
                right_error = np.sum(right_y != right_g)

                error = left_error + right_error

                if error < best_error:
                    best_error = error
                    best_feature = feature

            if best_feature is None:
                self.is_leaf = True
                self.label = statistics.mode(y)
                return

            self.is_leaf = False
            self.feature = best_feature

            left_id = X[:, best_feature] < 0.5
            right_id = X[:, best_feature] >= 0.5

            self.left = DT(self.opts)
            self.right = DT(self.opts)

            new_depth = remaining_depth - 1
            new_used = used_features + [best_feature]
            
            left_X = X[left_id]
            left_y = y[left_id]
            self.left.train_dt(left_X, left_y, new_depth, new_used)

            right_X = X[right_id]
            right_y = y[right_id]
            self.right.train_dt(right_X, right_y, new_depth, new_used)

    def train(self, X, y):
        """
        Build a decision tree based on the data from X and Y.  X is a
        matrix (N x D) for N many examples on D features.  Y is an
        N-length vector of +1/-1 entries.
        """
        self.train_dt(X, y, self.opts["max_depth"], [])

    def get_representation(self):
        """
        Return our internal representation: for DTs, this is just our
        tree structure -- i.e., ourselves
        """
        return self
