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
 *
 * @param bindingName Name of the binding in mlpack-world (e.g. "BINDING_NAME"
 *     in the _main.cpp file).
 * @param functionName TODO: seemingly duplicated parameter?  Always the same as
 *     bindingName according to our CMake configuration.  Maybe for other
 *     binding types it is different if an `mlpack_` is prepended or similar.
 * @param camelName Camelcase-modified `bindingName` to match DuckDB method
 *     naming requirements.
 * @param directoryName Name of the directory under mlpack/methods/ that this
 *     binding's _main.cpp file lives in.
 */
void PrintDuckDB(const std::string& bindingName,
                 const std::string& functionName,
                 const std::string& camelName,
                 const std::string& directoryName);

// Several helper functions follow. These could be relegated to an _impl.hpp
// but as they are short we keep them here.

/**
 * Helper function to match the end of a string.
 */
inline constexpr bool EndsWith(std::string_view str, std::string_view suffix) noexcept {
  return str.size() >= suffix.size() &&
    str.substr(str.size() - suffix.size()) == suffix;
}

/**
 * Helper function to remove substring at end of a string.
 */
inline std::string RemoveTrailing(std::string_view str, std::string_view suffix) noexcept {
  if (str.size() >= suffix.size() && str.substr(str.size() - suffix.size()) == suffix) {
    str.remove_suffix(suffix.size());
  }
  return std::string(str);
}

/**
 * Helper function to extract a 'method' 'verb' from a camelName.
 */
inline std::string CamelNameToMethod(const string& camelName) {
  if (EndsWith(camelName, "Train"))
    return RemoveTrailing(camelName, "Train");
  else if (EndsWith(camelName, "Classify"))
    return RemoveTrailing(camelName, "Classify");
  else if (EndsWith(camelName, "Probabilities"))
    return RemoveTrailing(camelName, "Probabilities");
  return camelName; // should we error?
}

/**
 * Helper function to infer a data variable name given a 'method' 'verb'
 * from a camelName.
 */
inline std::string DatanameFromCamelName(const string& camelName) {
  if (EndsWith(camelName, "Train"))
    return "training";
  else if (EndsWith(camelName, "Classify") ||
           EndsWith(camelName, "Probabilities"))
    return "test";
  return "training"; // should we error?
}



} // namespace duckdb
} // namespace bindings
} // namespace mlpack

#endif
