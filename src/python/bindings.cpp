
#include "binding.h"
#include "checkpoint.h"
#include "distcp.h"
#include "messages.h"
#include "state.h"
#include "tensor.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstring>
#include <future>
#include <map>
#include <mutex>
#include <set>

namespace nb   = nanobind;
namespace cipc = checkpoint::ipc;

namespace
{
using Buffer         = std::vector<char>;
using DictionaryKeys = std::map<std::string, std::set<std::string>>;

nb::dict StatePythonTypes();
}    // namespace

static constexpr std::string_view StateTypeName(StateNode::Type const& type)
{
    switch (type)
    {
    case StateNode::Type::Invalid: return "Invalid";
    case StateNode::Type::Dict: return "Dict";
    case StateNode::Type::Scalar: return "Scalar";
    case StateNode::Type::DynamicSizeBlob: return "DynamicSizeBlob";
    case StateNode::Type::DTensor: return "DTensor";
    case StateNode::Type::FixedSizeBlob: return "FixedSizeBlob";
    case StateNode::Type::Unknown: break;
    }
    return "Unknown";
}

static bool
RefreshTensorShard(DTensor& registered, TensorShard const& supplied, std::string_view path, std::string_view synchronizationState)
{
    auto previousShard = std::ranges::find_if(
        registered.shards, [&](TensorShard const& shard) { return shard.rank == supplied.rank && shard.sharddim == supplied.sharddim; });
    if (previousShard == registered.shards.end()) { return false; }
    if (previousShard->storageSize != supplied.storageSize)
    {
        throw std::runtime_error(fmt::format("State '{}' changed serialized size after registry synchronization: {} != {} bytes {}",
                                             path,
                                             supplied.storageSize,
                                             previousShard->storageSize,
                                             synchronizationState));
    }
    auto expectedShard   = *previousShard;
    expectedShard.handle = supplied.handle;
    expectedShard.device = supplied.device;
    registered.shards.erase(previousShard);
    registered.shards.insert(expectedShard);
    return true;
}
static DTensor& ShardedState(StateNode::Variant& data)
{
    if (std::holds_alternative<StateNode::FixedSizeBlob>(data)) { return std::get<StateNode::FixedSizeBlob>(data); }
    return std::get<DTensor>(data);
}

static DTensor const& ShardedState(StateNode::Variant const& data)
{
    if (std::holds_alternative<StateNode::FixedSizeBlob>(data)) { return std::get<StateNode::FixedSizeBlob>(data); }
    return std::get<DTensor>(data);
}

static bool IsShardedState(StateNode::Variant const& data)
{ return std::holds_alternative<DTensor>(data) || std::holds_alternative<StateNode::FixedSizeBlob>(data); }

namespace
{
struct PythonStateTree
{
    struct Accessor : PyStateDictAccessor
    {
        Accessor(StateTree* registry, PythonStateTree* state) : _types(StatePythonTypes()), _registry(registry), _state(state) {}

        [[nodiscard]] RankTopology GetRankTopo() const override { return _registry->Topo(); }
        [[nodiscard]] std::string  GetNodeId(StateNode::Handle node) const override;

        StateNode* AddDictionaryChild(StateNode::Handle parent, std::string_view name) override;
        StateNode* RegisterState(StateNode::Handle parent, std::string_view name, StateNode::Variant data) override;
        StateNode* RegisterStateByFQN(std::string_view fqn, StateNode::Variant data) override;
        void       AcquireTensorObjectRefForSnapshot(StateNode::Handle node, nb::object const& obj) override;
        void       RetainQuantHeader(std::unique_ptr<checkpoint::quant::Header> header) override;
        uint64_t   RetainBlobData(std::vector<char> data) override;

        nb::object      CaptureState(std::string const& path, nb::handle value);
        nb::object      DescribeState(std::string const& path, nb::handle value);
        nb::object      RestoreState(std::string const& path, nb::handle value);
        void            RecordContainer(std::string const& path, nb::handle value);
        void            ReservePath(std::string const& path);
        void            RegisterBlob(std::string_view path, Buffer bytes);
        DictionaryKeys  FinishRegistration();
        nb::dict const& Types() const { return _types; }
        bool            allowPartial{false};

        private:
        nb::dict              _types;
        DictionaryKeys        _keys;
        std::set<std::string> _paths;
        StateTree*            _registry{nullptr};
        PythonStateTree*      _state{nullptr};
    };

    explicit PythonStateTree(cipc::SessionId sessionId, RankTopology topology) : _localRegistry(sessionId, std::move(topology)) {}

    ~PythonStateTree()
    {
        if (Py_IsInitialized() != 0)
        {
            {
                nb::gil_scoped_release release;
                try
                {
                    WaitForAsyncCalls();
                } catch (std::exception const& ex)
                {
                    fmt::print(stderr, "Unhandled asynchronous state registration error: {}\n", ex.what());
                }
            }
            OnSnapshotComplete_();
        }
        else
        {
            for (auto& object : _tensorRefObjects) { static_cast<void>(object.release()); }
            static_cast<void>(_dictToScan.release());
        }
    }

    CLASS_DELETE_COPY_AND_MOVE(PythonStateTree);

    void FinalizeRegistry()
    {
        ChainAsyncCall([this] {
            if (!_snapshotRegistry)
            {
                FinalizeStateRegistry(_localRegistry);
                _snapshotRegistry = GetSnapshotRegistry(_localRegistry);
                Scan(*_snapshotRegistry);
            }
        });
    }

    void RegisterStateDict(nb::dict stateDict)
    {
        ChainAsyncCall([this, stateDict = std::move(stateDict)] mutable {
            if (!_registered && _localRegistry.IsFinalized())
            {
                throw std::runtime_error("Checkpoint state must be registered before registry synchronization");
            }
            _registered = true;
            {
                nb::gil_scoped_acquire acquire;
                _dictToScan = stateDict;
            }
            Scan(SnapshotRegistry());
        });
    }

    void Scan(StateTree& registry);
    void SaveCheckpoint(cipc::SnapshotId iteration, std::filesystem::path const& dirpath);

    template <typename TCall> void ChainAsyncCall(TCall&& call)    // NOLINT(cppcoreguidelines-missing-std-forward)
    {
        std::scoped_lock lock(_asyncMutex);
        _async = std::async(std::launch::async,
                            [previous = std::move(_async), next = std::function<void()>(std::forward<TCall>(call))] mutable {
                                try
                                {
                                    if (previous.valid()) { previous.get(); }
                                    next();
                                } catch (...)
                                {
                                    nb::gil_scoped_acquire acquire;
                                    next = {};
                                    throw;
                                }
                                {
                                    nb::gil_scoped_acquire acquire;
                                    next = {};
                                }
                            });
    }

    void WaitForAsyncCalls()
    {
        std::scoped_lock lock(_asyncMutex);
        if (_async.valid()) { _async.get(); }
    }

    [[nodiscard]] StateTree&       SnapshotRegistry() { return _snapshotRegistry ? *_snapshotRegistry : _localRegistry; }
    [[nodiscard]] StateTree const& SnapshotRegistry() const { return _snapshotRegistry ? *_snapshotRegistry : _localRegistry; }

    void SetStartedAt(int64_t startedAt) { SnapshotRegistry().startedAt = std::chrono::nanoseconds{startedAt}; }

    private:
    void ReleasePythonObjects_();

    void OnSnapshotComplete_()
    {
        {
            nb::gil_scoped_acquire acquire;
            ReleasePythonObjects_();
        }
    }

    RankTopology const                                      _topology;
    StateTree                                               _localRegistry;
    std::shared_ptr<StateTree>                              _snapshotRegistry;
    nb::dict                                                _dictToScan;
    std::vector<nb::object>                                 _tensorRefObjects;
    std::vector<std::unique_ptr<checkpoint::quant::Header>> _quantHeaders;
    std::vector<std::vector<char>>                          _blobStorage;
    std::mutex                                              _asyncMutex;
    std::future<void>                                       _async;
    bool                                                    _registered{false};
    DictionaryKeys                                          _dictionaryKeys;
};

using StateOperation = nb::object (PythonStateTree::Accessor::*)(std::string const&, nb::handle);

void ScanStateDictionary(PythonStateTree::Accessor& scan, nb::dict const& state, StateOperation operation);
}    // namespace

StateNode* PythonStateTree::Accessor::AddDictionaryChild(StateNode::Handle parent, std::string_view name)
{
    // TODO_NO_REPARENT : We need to traverse the dictionary even if the node isnt in the snapshotTree
    if (parent == StateNode::Handle::Invalid) { return nullptr; }
    if (_registry->IsFinalized())
    {
        auto const parentPath = _registry->GetNodeId(parent);
        auto const fqn        = parentPath.empty() ? std::string(name) : fmt::format("{}.{}", parentPath, name);
        auto const handle     = _registry->FindNodeByFQN(fqn);
        // TODO_NO_REPARENT : We need to traverse the dictionary even if the node isnt in the snapshotTree
        if (handle == StateNode::Handle::Invalid) { return nullptr; }
        auto& child = _registry->GetNode(handle);
        if (!std::holds_alternative<StateNode::Dict>(child.data))
        {
            throw std::runtime_error(fmt::format("supplied state '{}' changed container type", _registry->GetNodeId(child.handle)));
        }
        return &child;
    }
    auto& child = _registry->AddChild(parent, name);
    child.data  = StateNode::Dict{};
    return &child;
}

StateNode* PythonStateTree::Accessor::RegisterStateByFQN(std::string_view fqn, StateNode::Variant data)
{
    if (_registry->IsFinalized())
    {
        auto const handle = _registry->FindNodeByFQN(fqn);
        if (handle == StateNode::Handle::Invalid) { return nullptr; }
        auto const& node = _registry->GetNode(handle);
        return RegisterState(node.parent, node.name, std::move(data));
    }
    auto [name, parent] = _registry->FindOrAddNodeByFQN(fqn);
    return RegisterState(parent, name, std::move(data));
}

StateNode* PythonStateTree::Accessor::RegisterState(StateNode::Handle parent, std::string_view stateName, StateNode::Variant data)
{
    if (parent == StateNode::Handle::Invalid) { return nullptr; }
    if (stateName.contains('.'))
    {
        auto const prefix = _registry->GetNodeId(parent);
        return RegisterStateByFQN(prefix.empty() ? std::string(stateName) : fmt::format("{}.{}", prefix, stateName), std::move(data));
    }
    if (!_registry->IsFinalized())
    {
        auto [exists, childHandle] = _registry->FindChildNodeIfExists(parent, stateName);
        if (exists)
        {
            auto& child = _registry->GetNode(childHandle);
            if (IsShardedState(child.data) && data.index() == child.data.index())
            {
                auto&       registered = ShardedState(child.data);
                auto const& supplied   = ShardedState(data);
                auto const  path       = _registry->GetNodeId(child.handle);
                if (registered.durableDtype != supplied.durableDtype || registered.fulldim != supplied.fulldim)
                {
                    throw std::runtime_error(fmt::format("State '{}' changed tensor metadata before registry synchronization", path));
                }
                for (auto const& shard : supplied.shards)
                {
                    if (!RefreshTensorShard(registered, shard, path, "before registry synchronization")) { registered.AddShard(shard); }
                }
                return &child;
            }
            throw std::runtime_error(fmt::format("State '{}' was registered more than once before registry synchronization "
                                                 "(existing type {}, supplied type {})",
                                                 _registry->GetNodeId(child.handle),
                                                 StateTypeName(static_cast<StateNode::Type>(child.data.index())),
                                                 StateTypeName(static_cast<StateNode::Type>(data.index()))));
        }
        auto& child = _registry->AddChild(parent, stateName);
        child.data  = std::move(data);
        return &child;
    }

    auto const parentPath  = _registry->GetNodeId(parent);
    auto const fqn         = parentPath.empty() ? std::string(stateName) : fmt::format("{}.{}", parentPath, stateName);
    auto const childHandle = _registry->FindNodeByFQN(fqn);
    if (childHandle == StateNode::Handle::Invalid) { return nullptr; }

    auto& child = _registry->GetNode(childHandle);
    if (child.data.index() != data.index())
    {
        throw std::runtime_error(fmt::format("supplied state '{}' changed registered type", _registry->GetNodeId(child.handle)));
    }
    auto const path = _registry->GetNodeId(child.handle);
    if (data.index() == static_cast<size_t>(StateNode::Type::Scalar))
    {
        auto&       previous = std::get<StateNode::Scalar>(child.data);
        auto const& current  = std::get<StateNode::Scalar>(data);
        if (current.GetType() != previous.GetType())
        {
            throw std::runtime_error(fmt::format("State '{}' changed scalar type after registry synchronization", path));
        }
        static_cast<Primitives64Bit&>(previous) = static_cast<Primitives64Bit const&>(current);
    }
    else if (data.index() == static_cast<size_t>(StateNode::Type::DynamicSizeBlob))
    {
        auto&       previous = std::get<StateNode::DynamicSizeBlob>(child.data);
        auto const& current  = std::get<StateNode::DynamicSizeBlob>(data);
        previous.handle      = current.handle;
        previous.storageSize = current.storageSize;
    }
    else if (IsShardedState(data))
    {
        auto&       previous = ShardedState(child.data);
        auto const& current  = ShardedState(data);
        if (current.durableDtype != previous.durableDtype || current.fulldim != previous.fulldim)
        {
            throw std::runtime_error(fmt::format("State '{}' changed tensor metadata after registry synchronization", path));
        }
        bool captured = false;
        for (auto const& currentShard : current.shards)
        {
            captured = RefreshTensorShard(previous, currentShard, path, "after registry synchronization") || captured;
        }
        if (!captured) { return nullptr; }
    }
    return &child;
}

void PythonStateTree::Accessor::AcquireTensorObjectRefForSnapshot(StateNode::Handle /* node */, nb::object const& obj)
{ _state->_tensorRefObjects.push_back(obj); }

void PythonStateTree::Accessor::RetainQuantHeader(std::unique_ptr<checkpoint::quant::Header> header)
{ _state->_quantHeaders.push_back(std::move(header)); }

uint64_t PythonStateTree::Accessor::RetainBlobData(std::vector<char> data)
{
    _state->_blobStorage.push_back(std::move(data));
    return reinterpret_cast<uint64_t>(_state->_blobStorage.back().data());
}

// TODO_NO_REPARENT : We need to traverse the dictionary even if the node isnt in the snapshotTree
std::string PythonStateTree::Accessor::GetNodeId(StateNode::Handle node) const
{ return node == StateNode::Handle::Invalid ? std::string{} : _registry->GetNodeId(node); }

void PythonStateTree::ReleasePythonObjects_()
{
    _tensorRefObjects.clear();
    _quantHeaders.clear();
    _blobStorage.clear();
    _dictToScan.reset();
}

void PythonStateTree::Scan(StateTree& registry)
{
    if (!_registered) { return; }
    nb::gil_scoped_acquire acquire;
    Accessor               accessor{&registry, this};
    ScanStateDictionary(accessor, _dictToScan, &PythonStateTree::Accessor::CaptureState);
    _dictionaryKeys = accessor.FinishRegistration();
}

void PythonStateTree::SaveCheckpoint(cipc::SnapshotId iteration, std::filesystem::path const& dirpath)
{

    if (!_snapshotRegistry) { throw std::runtime_error("Snapshot registry is not available"); }
    ::SaveCheckpoint(*_snapshotRegistry, iteration, dirpath);
    OnSnapshotComplete_();
}

namespace
{
nb::dict StatePythonTypes()
{
    nb::dict   types;
    auto const torch          = nb::module_::import_("torch");
    auto const numpy          = nb::module_::import_("numpy");
    types["torch"]            = torch;
    types["numpy"]            = numpy;
    types["tensor"]           = torch.attr("Tensor");
    types["enum"]             = nb::module_::import_("enum").attr("Enum");
    types["namespace"]        = nb::module_::import_("argparse").attr("Namespace");
    types["simple_namespace"] = nb::module_::import_("types").attr("SimpleNamespace");
    types["array"]            = numpy.attr("ndarray");
    types["numpy_scalar"]     = numpy.attr("generic");
    types["generator"]        = torch.attr("Generator");
    types["dtype"]            = torch.attr("dtype");
    types["device"]           = torch.attr("device");
    return types;
}

bool StateIsNamespace(nb::handle value, nb::dict const& types)
{ return nb::isinstance(value, types["namespace"]) || nb::isinstance(value, types["simple_namespace"]); }

bool StateIsMapping(nb::handle value, nb::dict const& types)
{ return nb::isinstance<nb::dict>(value) || StateIsNamespace(value, types); }

bool StateIsContainer(nb::handle value, nb::dict const& types)
{ return StateIsMapping(value, types) || nb::isinstance<nb::list>(value) || nb::isinstance<nb::tuple>(value); }

nb::dict StateMapping(nb::handle value, nb::dict const& types)
{ return StateIsNamespace(value, types) ? nb::cast<nb::dict>(value.attr("__dict__")) : nb::cast<nb::dict>(value); }

std::string StatePath(std::string_view parent, nb::handle key)
{
    auto name = Str(nb::str(key));
    if (name.empty()) { throw std::invalid_argument("Native state keys must have nonempty addresses"); }
    return parent.empty() ? name : fmt::format("{}.{}", parent, name);
}

StateNode::Scalar ScalarState(nb::handle obj)
{
    if (nb::isinstance<bool>(obj)) { return StateNode::Scalar{nb::cast<bool>(obj)}; }
    if (nb::isinstance<nb::int_>(obj))
    {
        int        overflow    = 0;
        auto const signedValue = PyLong_AsLongLongAndOverflow(obj.ptr(), &overflow);
        if (PyErr_Occurred() != nullptr) { throw nb::python_error(); }
        if (overflow == 0) { return StateNode::Scalar{static_cast<int64_t>(signedValue)}; }
        if (overflow < 0) { throw std::out_of_range("Checkpoint integer is below the signed 64-bit range"); }
        auto const unsignedValue = PyLong_AsUnsignedLongLong(obj.ptr());
        if (PyErr_Occurred() != nullptr) { throw nb::python_error(); }
        return StateNode::Scalar{static_cast<uint64_t>(unsignedValue)};
    }
    if (nb::isinstance<nb::float_>(obj)) { return StateNode::Scalar{nb::cast<double>(obj)}; }
    throw std::invalid_argument("Unsupported checkpoint scalar type");
}

nb::object ScalarPythonValue(StateNode::Scalar const& scalar)
{
    auto const type = scalar.GetType();
    if (Primitives64Bit::Type::IsUnknown(type)) { return nb::none(); }
    if (Primitives64Bit::Type::IsBoolean(type)) { return nb::bool_(scalar.Cast<bool>()); }
    if (Primitives64Bit::Type::IsSigned(type)) { return nb::int_(scalar.Cast<int64_t>()); }
    if (Primitives64Bit::Type::IsUnsigned(type)) { return nb::int_(scalar.Cast<uint64_t>()); }
    if (Primitives64Bit::Type::IsFloat(type)) { return nb::float_(scalar.Cast<double>()); }
    throw std::invalid_argument("Unsupported checkpoint scalar type");
}

nb::object StateTuple(nb::handle target, nb::list const& values)
{ return nb::hasattr(target, "_fields") ? nb::borrow<nb::object>(target.type())(*values) : nb::borrow<nb::object>(target.type())(values); }

nb::object RegisterStateDictRecr(PythonStateTree::Accessor&     scan,
                                 nb::handle                     value,
                                 std::string const&             path,
                                 StateOperation                 operation,
                                 std::unordered_set<PyObject*>& active,
                                 size_t                         depth)
{
    if (depth > 100) { throw std::invalid_argument("Native checkpoint nesting exceeds the supported depth"); }
    auto const& types = scan.Types();
    if (!StateIsContainer(value, types)) { return (scan.*operation)(path, value); }
    if (!active.insert(value.ptr()).second) { throw std::invalid_argument("Native state contains a recursive container"); }
    if (operation == &PythonStateTree::Accessor::CaptureState) { scan.RecordContainer(path, value); }
    if (StateIsMapping(value, types))
    {
        auto mapping = StateMapping(value, types);
        for (auto key : mapping.keys())
        {
            auto previous = nb::borrow<nb::object>(mapping[key]);
            auto restored = RegisterStateDictRecr(scan, previous, StatePath(path, key), operation, active, depth + 1);
            if (!restored.is(previous)) { mapping[key] = restored; }
        }
        active.erase(value.ptr());
        return nb::borrow<nb::object>(value);
    }
    bool const tuple  = nb::isinstance<nb::tuple>(value);
    auto       result = nb::borrow<nb::object>(value);
    for (size_t index = 0; index < nb::len(value); ++index)
    {
        auto previous = nb::borrow<nb::object>(value[index]);
        auto restored = RegisterStateDictRecr(scan, previous, StatePath(path, nb::int_(index)), operation, active, depth + 1);
        if (restored.is(previous)) { continue; }
        if (tuple && result.is(value)) { result = nb::list(value); }
        result[index] = restored;
    }
    active.erase(value.ptr());
    return tuple && !result.is(value) ? StateTuple(value, nb::cast<nb::list>(result)) : nb::borrow<nb::object>(value);
}

void ScanStateDictionary(PythonStateTree::Accessor& scan, nb::dict const& state, StateOperation operation)
{
    std::unordered_set<PyObject*> active;
    static_cast<void>(RegisterStateDictRecr(scan, state, {}, operation, active, 0));
}

std::string_view BlobPythonBytes(StateNode::DynamicSizeBlob const& blob)
{
    if (blob.storageSize != 0 && blob.handle == 0) { throw std::invalid_argument("Checkpoint blob has no backing storage"); }
    return {reinterpret_cast<char const*>(blob.handle), static_cast<size_t>(blob.storageSize)};    // NOLINT
}

void FillTensorDestination(StateNode const& node, nb::handle target, nb::dict const& types)
{
    auto const& tensor = std::get<DTensor>(node.data);
    nb::object  destination
        = nb::hasattr(target, "_local_tensor") ? nb::object(target.attr("_local_tensor")) : nb::borrow<nb::object>(target);
    if (tensor.shards.empty())
    {
        if (nb::cast<uint64_t>(destination.attr("numel")()) == 0) { return; }
        throw std::invalid_argument("Loaded tensor has no local storage");
    }
    if (tensor.shards.size() != 1) { throw std::invalid_argument("Dense tensor destination requires one local shard"); }
    auto const& shard = *tensor.shards.begin();
    if (nb::cast<uint64_t>(destination.attr("numel")()) * Tensor::GetDTypeSize(tensor.durableDtype) != shard.storageSize)
    {
        throw std::invalid_argument("Loaded tensor size does not match destination storage");
    }
    if (shard.storageSize == 0) { return; }
    auto const raw   = nb::bytes(reinterpret_cast<char const*>(shard.handle), static_cast<size_t>(shard.storageSize));    // NOLINT
    auto const torch = types["torch"];
    auto       value = torch.attr("frombuffer")(nb::module_::import_("builtins").attr("bytearray")(raw),
                                                nb::arg("dtype") = TorchDtypeObject(tensor.durableDtype));
    destination.attr("detach")().attr("copy_")(value.attr("reshape")(destination.attr("shape")));
}
}    // namespace

void PythonStateTree::Accessor::RecordContainer(std::string const& path, nb::handle value)
{
    auto& signature = _keys[path];
    if (StateIsMapping(value, _types))
    {
        for (auto key : StateMapping(value, _types).keys()) { signature.insert(Str(nb::str(key))); }
    }
    else
    {
        for (size_t index = 0; index < nb::len(value); ++index) { signature.insert(std::to_string(index)); }
    }
    if (_registry->IsFinalized() && (!_state->_dictionaryKeys.contains(path) || _state->_dictionaryKeys.at(path) != signature))
    {
        throw std::runtime_error(
            fmt::format("Checkpoint dictionary keys changed after registry synchronization: {}", path.empty() ? "<root>" : path));
    }
}

DictionaryKeys PythonStateTree::Accessor::FinishRegistration()
{
    if (_registry->IsFinalized() && _state->_dictionaryKeys.size() != _keys.size())
    {
        throw std::runtime_error("Checkpoint dictionary keys changed after registry synchronization");
    }
    return std::move(_keys);
}

void PythonStateTree::Accessor::ReservePath(std::string const& path)
{
    for (auto position = path.find('.'); position != std::string::npos; position = path.find('.', position + 1))
    {
        if (_paths.contains(path.substr(0, position)))
        {
            throw std::invalid_argument(fmt::format("Native checkpoint addresses overlap at '{}'", path));
        }
    }
    auto const childPrefix = path + '.';
    auto const child       = _paths.lower_bound(childPrefix);
    if ((child != _paths.end() && child->starts_with(childPrefix)) || !_paths.insert(path).second)
    {
        throw std::invalid_argument(fmt::format("Native checkpoint addresses overlap at '{}'", path));
    }
}

void PythonStateTree::Accessor::RegisterBlob(std::string_view path, Buffer bytes)
{
    auto const size   = bytes.size();
    auto const handle = reinterpret_cast<uint64_t>(bytes.data());
    auto*      node
        = RegisterStateByFQN(path, StateNode::DynamicSizeBlob{.replicas = {GetRankTopo().rank}, .handle = handle, .storageSize = size});
    if (node != nullptr) { RetainBlobData(std::move(bytes)); }
}

nb::object PythonStateTree::Accessor::CaptureState(std::string const& path, nb::handle value)
{
    auto normalized = nb::borrow<nb::object>(value);
    if (nb::isinstance(normalized, _types["enum"])) { normalized = normalized.attr("value"); }
    if (nb::isinstance(normalized, _types["numpy_scalar"])) { normalized = normalized.attr("item")(); }
    bool const sharded = IsTorchShardedState(normalized);
    if (!sharded) { ReservePath(path); }
    auto const key = nb::str(path.c_str(), path.size());
    if (nb::isinstance(normalized, _types["tensor"]) && nb::cast<uint64_t>(normalized.attr("numel")()) == 0) { RegisterBlob(path, {}); }
    else if (TryRegisterTorchStateDict(*this, StateNode::Handle::Root, key, normalized)) {}
    else if (nb::isinstance<bool>(normalized) || nb::isinstance<nb::int_>(normalized) || nb::isinstance<nb::float_>(normalized))
    {
        RegisterStateByFQN(path, ScalarState(normalized));
    }
    else if (normalized.is_none()) { RegisterStateByFQN(path, StateNode::Scalar{nullptr}); }
    else if (nb::isinstance<nb::str>(normalized))
    {
        auto const text = StrView(nb::cast<nb::str>(normalized));
        RegisterBlob(path, Buffer(text.begin(), text.end()));
    }
    else if (nb::isinstance<nb::bytes>(normalized))
    {
        auto const bytes = nb::cast<nb::bytes>(normalized);
        RegisterBlob(path, Buffer(bytes.c_str(), bytes.c_str() + bytes.size()));
    }
    else if (PyMemoryView_Check(normalized.ptr()))
    {
        Py_buffer buffer{};
        if (PyObject_GetBuffer(normalized.ptr(), &buffer, PyBUF_CONTIG_RO) != 0) { throw nb::python_error(); }
        auto   release = std::unique_ptr<Py_buffer, decltype(&PyBuffer_Release)>(&buffer, &PyBuffer_Release);
        Buffer bytes(static_cast<size_t>(buffer.len));
        if (!bytes.empty()) { std::memcpy(bytes.data(), buffer.buf, bytes.size()); }
        RegisterBlob(path, std::move(bytes));
    }
    else if (nb::isinstance(normalized, _types["array"]))
    {
        auto const dtype = normalized.attr("dtype");
        if (nb::cast<bool>(dtype.attr("hasobject")) || !dtype.attr("fields").is_none())
        {
            throw std::invalid_argument("Native state supports NumPy arrays with primitive dtypes");
        }
        auto const bytes = nb::cast<nb::bytes>(normalized.attr("tobytes")());
        RegisterBlob(path, Buffer(bytes.c_str(), bytes.c_str() + bytes.size()));
    }
    else if (nb::isinstance(normalized, _types["device"]))
    {
        auto const name = Str(nb::str(normalized));
        RegisterBlob(path, Buffer(name.begin(), name.end()));
    }
    else
    {
        throw std::invalid_argument(fmt::format("Unsupported native checkpoint value type: {}", nb::str(value.type())));
    }
    return nb::borrow<nb::object>(value);
}

nb::object PythonStateTree::Accessor::DescribeState(std::string const& path, nb::handle value)
{
    if (!TryRegisterTorchLoadStateDict(*this, nb::str(path.c_str(), path.size()), value)) { RegisterStateByFQN(path, std::monostate{}); }
    return nb::borrow<nb::object>(value);
}

nb::object PythonStateTree::Accessor::RestoreState(std::string const& path, nb::handle target)
{
    auto const handle = _registry->FindNodeByFQN(path);
    if (handle == StateNode::Handle::Invalid || _registry->GetNode(handle).GetType() == StateNode::Type::Invalid)
    {
        if (!allowPartial && !(nb::hasattr(target, "device_mesh") && target.attr("device_mesh").attr("get_coordinate")().is_none()))
        {
            throw std::invalid_argument("Missing checkpoint value: " + path);
        }
        return nb::borrow<nb::object>(target);
    }
    auto const& node = _registry->GetNode(handle);
    if (std::holds_alternative<DTensor>(node.data))
    {
        if (!nb::isinstance(target, _types["tensor"]))
        {
            throw std::invalid_argument("Checkpoint tensor has no tensor destination: " + path);
        }
        FillTensorDestination(node, target, _types);
        return nb::borrow<nb::object>(target);
    }
    auto       prototype = nb::isinstance(target, _types["enum"]) ? nb::object(target.attr("value")) : nb::borrow<nb::object>(target);
    nb::object value;
    if (auto const* scalar = std::get_if<StateNode::Scalar>(&node.data))
    {
        if (Primitives64Bit::Type::IsUnknown(scalar->GetType())) { return nb::none(); }
        value = nb::isinstance(target, _types["dtype"]) ? TorchDtypeObject(static_cast<Tensor::DType>(scalar->Cast<int64_t>()))
                                                        : ScalarPythonValue(*scalar);
    }
    else if (auto const* blob = std::get_if<StateNode::DynamicSizeBlob>(&node.data))
    {
        auto const raw = BlobPythonBytes(*blob);
        if (nb::isinstance(target, _types["tensor"]))
        {
            if (!raw.empty() || nb::cast<uint64_t>(target.attr("numel")()) != 0)
            {
                throw std::invalid_argument("Checkpoint blob does not match an empty tensor destination: " + path);
            }
            return nb::borrow<nb::object>(target);
        }
        if (nb::isinstance<nb::str>(prototype)) { value = nb::str(raw.data(), raw.size()); }
        else if (nb::isinstance<nb::bytes>(prototype)) { value = nb::bytes(raw.data(), raw.size()); }
        else if (PyMemoryView_Check(prototype.ptr()))
        {
            value = nb::module_::import_("builtins").attr("memoryview")(nb::bytes(raw.data(), raw.size()));
        }
        else if (nb::isinstance(target, _types["device"])) { value = _types["torch"].attr("device")(nb::str(raw.data(), raw.size())); }
        else if (nb::isinstance(target, _types["array"]))
        {
            auto values = _types["numpy"].attr("frombuffer")(nb::bytes(raw.data(), raw.size()), nb::arg("dtype") = target.attr("dtype"));
            _types["numpy"].attr("copyto")(target, values.attr("reshape")(target.attr("shape")));
            return nb::borrow<nb::object>(target);
        }
        else if (nb::isinstance(target, _types["generator"]))
        {
            auto bytes = nb::module_::import_("builtins").attr("bytearray")(nb::bytes(raw.data(), raw.size()));
            auto state = _types["torch"].attr("frombuffer")(bytes, nb::arg("dtype") = _types["torch"].attr("uint8"));
            target.attr("set_state")(state);
            return nb::borrow<nb::object>(target);
        }
        else
        {
            throw std::invalid_argument("Checkpoint blob has no supported destination type: " + path);
        }
    }
    else
    {
        throw std::invalid_argument("Checkpoint value has no supported destination: " + path);
    }
    if (nb::isinstance(target, _types["enum"])) { return nb::borrow<nb::object>(target.type())(value); }
    if (nb::isinstance(target, _types["numpy_scalar"])) { return nb::borrow<nb::object>(target.type())(value); }
    return value;
}

void LoadPythonCheckpoint(PythonStateTree& self, std::filesystem::path const& path, nb::dict const& state, bool allowPartial)
{
    {
        nb::gil_scoped_release release;
        self.WaitForAsyncCalls();
    }
    auto const&               source = self.SnapshotRegistry();
    StateTree                 registry(source.SessionId(), source.Topo());
    PythonStateTree::Accessor accessor(&registry, &self);
    ScanStateDictionary(accessor, state, &PythonStateTree::Accessor::DescribeState);
    std::vector<ByteStorage> storage;
    {
        nb::gil_scoped_release release;
        storage = checkpoint::distcp::ReadCheckpoint(path, registry, allowPartial);
    }
    accessor.allowPartial = allowPartial;
    ScanStateDictionary(accessor, state, &PythonStateTree::Accessor::RestoreState);
}

static void RegisterStateDict(PythonStateTree& self, nb::dict const& stateDict)
{
    auto                   extraDictRef = nb::dict(stateDict);
    nb::gil_scoped_release release;
    self.RegisterStateDict(std::move(extraDictRef));
}

static void SaveAsync(PythonStateTree& self, int iteration, std::filesystem::path const& dirpath)
{
    nb::gil_scoped_release release;
    self.ChainAsyncCall([&self, iteration, dirpath] { self.SaveCheckpoint(static_cast<cipc::SnapshotId>(iteration), dirpath); });
}

NB_MODULE(checkpoint, m)    // NOLINT
{
    m.def(
        "wait_for_ckpt_finalize",
        [](uint32_t sessionId, int64_t iteration) {
            nb::gil_scoped_release release;
            WaitForCkptFinalize(sessionId, iteration);
        },
        nb::arg("session_id"),
        nb::arg("iteration"));
    auto cls = nb::class_<PythonStateTree>(std::move(m), "model_state");

    cls.def_static(
           "create_root",
           [](uint32_t                 sessionId,
              uint32_t                 globalRank,
              uint32_t                 globalWorldSize,
              std::vector<std::string> peers,
              uint32_t                 ranksPerPeer,
              uint32_t                 peersPerNode) {
               if (ranksPerPeer == 0)
               {
                   if (peers.empty())
                   {
                       throw std::runtime_error("create_root: ranks_per_peer auto-detect requires a non-empty peers list");
                   }
                   auto numPeers = static_cast<uint32_t>(peers.size());
                   ranksPerPeer  = (globalWorldSize + numPeers - 1) / numPeers;
               }
               else
               {
                   if (peers.empty())
                   {
                       if (ranksPerPeer == globalWorldSize) { peers.emplace_back("localhost"); }
                       else
                       {
                           throw std::runtime_error("create_root: peers list cannot be empty when ranks_per_peer is specified and not "
                                                    "equal to global_world_size");
                       }
                   }
                   else if (peers.size() * ranksPerPeer < globalWorldSize)
                   {
                       throw std::runtime_error(
                           fmt::format("create_root: peers list size {} is too small for global_world_size {} and ranks_per_peer {}",
                                       peers.size(),
                                       globalWorldSize,
                                       ranksPerPeer));
                   }
               }
               return std::make_unique<PythonStateTree>(static_cast<cipc::SessionId>(sessionId),
                                                        RankTopology{
                                                            .rank         = Rank{globalRank},
                                                            .worldSize    = Rank{globalWorldSize},
                                                            .ranksPerPeer = ranksPerPeer,
                                                            .peersPerNode = peersPerNode,
                                                            .peers        = std::move(peers),
                                                        });
           },
           nb::arg("session_id"),
           nb::arg("global_rank"),
           nb::arg("global_world_size"),
           nb::arg("peers"),
           nb::arg("ranks_per_peer") = 0,
           nb::arg("peers_per_node") = 1)
        .def_prop_ro("session_id", [](PythonStateTree const& self) { return static_cast<uint32_t>(self.SnapshotRegistry().SessionId()); })
        .def_prop_ro("globalRank", [](PythonStateTree const& self) { return static_cast<uint32_t>(self.SnapshotRegistry().GlobalRank()); })
        .def_prop_ro("globalWorldSize",
                     [](PythonStateTree const& self) { return static_cast<uint32_t>(self.SnapshotRegistry().GlobalWorldSize()); })
        .def_prop_rw(
            "startedAt",
            [](PythonStateTree const& self) { return self.SnapshotRegistry().startedAt.count(); },
            [](PythonStateTree& self, int64_t startedAt) { self.SetStartedAt(startedAt); })
        .def("register_state_dict", &RegisterStateDict, nb::arg("state_dict"))
        .def("finalize_registry",
             [](PythonStateTree& self) {
                 nb::gil_scoped_release release;
                 self.FinalizeRegistry();
             })
        .def_prop_ro("snapshot_size",
                     [](PythonStateTree& self) {
                         nb::gil_scoped_release release;
                         self.WaitForAsyncCalls();
                         return self.SnapshotRegistry().GetTotalSnapshotStateSizeInBytes();
                     })
        .def("save_async", &SaveAsync, nb::arg("iteration"), nb::arg("dirpath"))
        .def(
            "save",
            [](PythonStateTree& self, int iteration, std::filesystem::path const& dirpath) {
                SaveAsync(self, iteration, dirpath);
                nb::gil_scoped_release release;
                self.WaitForAsyncCalls();
            },
            nb::arg("iteration"),
            nb::arg("dirpath"))
        .def("wait_for_async_completion",
             [](PythonStateTree& self) {
                 nb::gil_scoped_release release;
                 self.WaitForAsyncCalls();
             })
        .def("load_checkpoint", &LoadPythonCheckpoint, nb::arg("path"), nb::arg("state_dict"), nb::arg("allow_partial_load"));
}
