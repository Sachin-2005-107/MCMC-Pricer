#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <numeric>
#include <fstream>
#include <sstream>
#include <string>

using namespace std;

// Parses the CSV file to extract the price column
void parser(string s, vector<double> &data) {
    data.clear();
    fstream file(s, ios::in);
    if (!file.is_open()) {
        cerr << "Error: Could not open file " << s << endl;
        return;
    }
    string t;
    getline(file, t); // Skip header
    while (getline(file, t)) {
        stringstream ss(t);
        int i = 0;
        string u;
        while (getline(ss, u, ',')) {
            i++;
            if (i == 2) { // Assuming price is in the 2nd column
                data.push_back(stod(u));
                break;
            }
        }
    }
    file.close();
}

// Converts raw prices to log returns
vector<double> compute_log_returns(const vector<double>& prices) {
    vector<double> log_returns;
    for (size_t i = 1; i < prices.size(); i++) {
        log_returns.push_back(log(prices[i] / prices[i - 1]));
    }
    return log_returns;
}

// Calculates the log-likelihood of observing the log returns given a specific volatility
double log_likelihood(const vector<double>& returns, double sigma) {
    if (sigma <= 0.0) return -INFINITY; 
    
    double log_l = 0.0;
    double variance = sigma * sigma;
    
    for (double r : returns) {
        log_l += -0.5 * log(2.0 * M_PI * variance) - (r * r) / (2.0 * variance);
    }
    return log_l;
}

// Flat prior for volatility
double log_prior(double sigma) {
    if (sigma > 0.0 && sigma < 1.0) {
        return 0.0; 
    }
    return -INFINITY;
}

// Metropolis-Hastings algorithm to estimate posterior volatility
double estimate_volatility_mcmc(const vector<double>& historical_returns, int iterations) {
    random_device rd;
    mt19937 gen(rd());
    normal_distribution<double> proposal_dist(0.0, 0.005); // Smaller step size for high-frequency data
    uniform_real_distribution<double> uniform_dist(0.0, 1.0);

    double current_sigma = 0.01; // Initial guess for 5-min interval volatility
    double current_log_prob = log_likelihood(historical_returns, current_sigma) + log_prior(current_sigma);
    
    vector<double> accepted_sigmas;
    int burn_in = iterations / 10; 

    for (int i = 0; i < iterations; ++i) {
        double proposed_sigma = current_sigma + proposal_dist(gen);
        double proposed_log_prob = log_likelihood(historical_returns, proposed_sigma) + log_prior(proposed_sigma);

        double log_acceptance_ratio = proposed_log_prob - current_log_prob;

        if (log(uniform_dist(gen)) < log_acceptance_ratio) {
            current_sigma = proposed_sigma;
            current_log_prob = proposed_log_prob;
        }

        if (i >= burn_in) {
            accepted_sigmas.push_back(current_sigma);
        }
    }

    double sum = accumulate(accepted_sigmas.begin(), accepted_sigmas.end(), 0.0);
    return sum / accepted_sigmas.size();
}

// Standard Monte Carlo to price a European Call Option
double price_european_call_mc(double S0, double K, double r, double sigma, double T, int num_simulations) {
    random_device rd;
    mt19937 gen(rd());
    normal_distribution<double> standard_normal(0.0, 1.0);

    double payoff_sum = 0.0;

    for (int i = 0; i < num_simulations; ++i) {
        double Z = standard_normal(gen);
        double ST = S0 * exp((r - 0.5 * sigma * sigma) * T + sigma * sqrt(T) * Z);
        payoff_sum += max(ST - K, 0.0);
    }

    return exp(-r * T) * (payoff_sum / num_simulations); 
}

int main() {
    vector<double> raw_prices;
    
    // 1. Parse the provided CSV file
    parser("AAPL_5min_data.csv", raw_prices);
    
    if(raw_prices.empty()) {
        cout << "Failed to load data or file is empty." << endl;
        return -1;
    }

    // 2. Compute the log returns
    vector<double> historical_returns = compute_log_returns(raw_prices);
    cout << "Loaded " << historical_returns.size() << " return periods." << endl;

    // 3. Estimate volatility using MCMC
    int mcmc_iterations = 50000;
    double estimated_interval_sigma = estimate_volatility_mcmc(historical_returns, mcmc_iterations);
    
    // Annualize the 5-minute volatility
    // Assuming 252 trading days and 78 intervals (6.5 hours) per day -> 19,656 intervals per year
    double intervals_per_year = 252.0 * 78.0; 
    double annualized_sigma = estimated_interval_sigma * sqrt(intervals_per_year);
    
    cout << "MCMC Estimated 5-Min Volatility: " << estimated_interval_sigma << endl;
    cout << "Annualized Volatility: " << annualized_sigma << endl;

    // 4. Price the option using the estimated parameter
    double spot_price = raw_prices.back(); // Use the most recent price from the data
    double strike_price = 150.0;           // Matches your original engine parameters
    double risk_free_rate = 0.10;          // Matches your original engine parameters
    double time_to_maturity = 1.0;         // 1 year
    int mc_simulations = 100000;

    double call_price = price_european_call_mc(
        spot_price, strike_price, risk_free_rate, annualized_sigma, time_to_maturity, mc_simulations
    );

    cout << "------------------------------------------" << endl;
    cout << "Spot Price: $" << spot_price << endl;
    cout << "Strike Price: $" << strike_price << endl;
    cout << "European Call Option Price: $" << call_price << endl;

    return 0;
}