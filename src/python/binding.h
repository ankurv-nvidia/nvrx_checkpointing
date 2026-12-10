
#include "checkpoint.h"
#include "fmttensor.h"
#include "quant.h"
#include "tensor.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <utility>
#include <vector>

template <typename T, typename TPy> static bool IsTuple(TPy const& tupleObj)
{
    for (size_t i = 0; i < tupleObj.size(); ++i)
    {
        if (!nanobind::isinstance<T>(tupleObj[i])) { return false; }
    }
    return true;
}

inline std::string_view StrView(nanobind::str const& s, std::string_view const& nullReplacement = {})
{
    Py_ssize_t  size = 0;
    auto const* ptr  = PyUnicode_AsUTF8AndSize(s.ptr(), &size);
    return ptr == nullptr ? nullReplacement : std::string_view{ptr, static_cast<size_t>(size)};
}

inline std::string Str(nanobind::str const& s, std::string_view const& nullReplacement = {})
{
    Py_ssize_t  size = 0;
    auto const* ptr  = PyUnicode_AsUTF8AndSize(s.ptr(), &size);
    return ptr == nullptr ? std::string(nullReplacement) : std::string{ptr, static_cast<size_t>(size)};
}

template <> struct fmt::formatter<nanobind::str> : fmt::formatter<std::string_view>
{
    auto format(nanobind::str const& obj, fmt::format_context& ctx) const    // NOLINT
    { return fmt::format_to(ctx.out(), "{}", StrView(obj, "<null>")); }
};

struct PySlot
{
    nanobind::handle container;
    nanobind::handle key;
};

// Builds the Python value for a slot from its loaded checkpoint node and the slot's current value.
using PyDecoder = nanobind::object (*)(StateTree const& tree, StateNode const& node, nanobind::handle current);

class PyStateDictAccessor
{
    public:
    PyStateDictAccessor()          = default;
    virtual ~PyStateDictAccessor() = default;
    CLASS_DELETE_COPY_AND_MOVE(PyStateDictAccessor);

    [[nodiscard]] virtual bool Loading() const { return false; }
    virtual void               Restore(StateNode const& /* node */, PySlot /* slot */, PyDecoder /* decoder */) {}

    [[nodiscard]] virtual RankTopology GetRankTopo() const                     = 0;
    [[nodiscard]] virtual std::string  GetNodeId(StateNode::Handle node) const = 0;

    virtual StateNode* AddDictionaryChild(StateNode::Handle parent, std::string_view name)                     = 0;
    virtual StateNode* RegisterState(StateNode::Handle parent, std::string_view name, StateNode::Variant data) = 0;
    virtual StateNode* RegisterStateByFQN(std::string_view name, StateNode::Variant data)                      = 0;
    virtual void       AcquireTensorObjectRefForSnapshot(StateNode::Handle node, nanobind::object const& obj)  = 0;
    virtual void       RetainQuantHeader(std::unique_ptr<checkpoint::quant::Header> header)                    = 0;
    virtual uint64_t   RetainBlobData(std::vector<char> data)                                                  = 0;

    StateNode* RegisterState(StateNode::Handle parent, std::string_view name, std::vector<char> data)
    {
        auto const size   = data.size();
        auto const handle = reinterpret_cast<uint64_t>(data.data());
        auto*      node   = RegisterState(
            parent, name, StateNode::DynamicSizeBlob{.replicas = {GetRankTopo().rank}, .handle = handle, .storageSize = size});
        if (node != nullptr) { RetainBlobData(std::move(data)); }
        return node;
    }

    template <typename TData>
    StateNode* RegisterState(StateNode::Handle parent, std::string_view name, TData data, PySlot slot, PyDecoder decoder)
    {
        auto* node = RegisterState(parent, name, std::move(data));
        if (node != nullptr) { Restore(*node, slot, decoder); }
        return node;
    }
};

bool TryRegisterTorchStateDict(PyStateDictAccessor& scan,
                               StateNode::Handle    node,
                               nanobind::str const& key,
                               nanobind::handle     val,
                               PySlot               slot);

// Detect a list-of-DTensor (what `apply_factories` produces in place of a
// ShardedTensorFactory) and register every element. Returns false on any other
// list shape so the generic walker keeps owning the existing list cases.
bool TryRegisterTorchStateDictList(PyStateDictAccessor&  scan,
                                   StateNode::Handle     node,
                                   nanobind::str const&  key,
                                   nanobind::list const& listObj);

void RegisterStateDictRecr(PyStateDictAccessor&           scan,
                           StateNode::Handle              node,
                           nanobind::dict const&          container,
                           bool                           recursive,
                           std::unordered_set<PyObject*>& visited);
