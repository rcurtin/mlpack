/**
 * @file bindings/duckdb/print_duckdb.hpp
 *
 * Definition of utility PrintDuckDB() function.
 *
 * mlpack is free software; you may redistribute it and/or modify it under the
 * terms of the 3-clause BSD license.  You should have received a copy of the
 * 3-clause BSD license along with mlpack.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#ifndef MLPACK_BINDINGS_DUCKDB_PRINT_DUCKDB_HPP
#define MLPACK_BINDINGS_DUCKDB_PRINT_DUCKDB_HPP

#include <mlpack/core.hpp>

using namespace std;

namespace mlpack {
namespace bindings {
namespace duckdb {

/**
 * Print the code for the .cpp part of a DuckDB binding for an mlpack program to
 * stdout.
 */
void PrintDuckDB(const std::string& bindingName,
                 const std::string& functionName,
                 const std::string& camelName);

// Several helper functions follow. These could be relegated to an _impl.hpp
// but as they are short we keep them here.

/**
 * Helper function to match the end of a string.
 */
inline constexpr bool endsWith(std::string_view str, std::string_view suffix) noexcept {
  return str.size() >= suffix.size() &&
    str.substr(str.size() - suffix.size()) == suffix;
}

/**
 * Helper function to remove substring at end of a string.
 */
inline std::string removeTrailing(std::string_view str, std::string_view suffix) noexcept {
  if (str.size() >= suffix.size() && str.substr(str.size() - suffix.size()) == suffix) {
    str.remove_suffix(suffix.size());
  }
  return std::string(str);
}

/**
 * Helper function to extract a 'method' 'verb' from a camelName.
 */
inline std::string camelNameToMethod(const string& camelName) {
  if (endsWith(camelName, "Train"))
    return removeTrailing(camelName, "Train");
  else if (endsWith(camelName, "Classify"))
    return removeTrailing(camelName, "Classify");
  else if (endsWith(camelName, "Probabilities"))
    return removeTrailing(camelName, "Probabilities");
  return camelName; // should we error?
}

/**
 * Helper function to infer a data variable name given a 'method' 'verb'
 * from a camelName.
 */
inline std::string datanameFromCamelName(const string& camelName) {
  if (endsWith(camelName, "Train"))
    return "training";
  else if (endsWith(camelName, "Classify") ||
           endsWith(camelName, "Probabilities"))
    return "test";
  return "training"; // should we error?
}



} // namespace duckdb
} // namespace bindings
} // namespace mlpack

#endif
